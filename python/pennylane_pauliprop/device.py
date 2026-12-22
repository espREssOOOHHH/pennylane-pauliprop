"""Analytic PennyLane Device for the native Pauli propagation core."""

import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from itertools import islice

import numpy as np
import pennylane as qml
from pennylane.devices import Device, ExecutionConfig
from pennylane.math import Interface
from pennylane.transforms.core import CompilePipeline

from . import _core
from ._channels import CorrelatedXXFlip, noise_probability
from ._core import ResourceLimitError
from ._variance import VariancePlan

_CLIFFORD = {
    "PauliX",
    "PauliY",
    "PauliZ",
    "Hadamard",
    "S",
    "Adjoint(S)",
    "CNOT",
    "CY",
    "CZ",
    "SWAP",
}
_ROTATIONS = {"RX", "RY", "RZ"}
_PAULI_ROTATIONS = {"PauliRot", "MultiRZ", "IsingXX", "IsingYY", "IsingZZ"}
_NOISE_CHANNELS = {
    "DepolarizingChannel",
    "AmplitudeDamping",
    "BitFlip",
    "PhaseFlip",
    "PhaseDamping",
    "CorrelatedXXFlip",
}
_NOOPS = {"Identity", "GlobalPhase"}
_DECOMPOSE = {
    "Rot",
    "PhaseShift",
    "T",
    "Adjoint(T)",
    "SX",
    "Adjoint(SX)",
    "CRX",
    "CRY",
    "CRZ",
    "Toffoli",
    "CSWAP",
    "U1",
    "U2",
    "U3",
}
_NATIVE_GATES = _CLIFFORD | _ROTATIONS | _PAULI_ROTATIONS | _NOOPS | _NOISE_CHANNELS
_MAX_PROBABILITY_WIRES = 8
_MAX_VARIANCE_TERMS = 16
_STAT_NAMES = (
    "discarded_l1",
    "discarded_l2_squared",
    "peak_terms",
    "generated_terms",
    "merged_terms",
    "discarded_terms",
)


class PauliPropagationDevice(Device):
    """CPU Pauli propagation for analytic measurements."""

    name = "PennyLane Pauli Propagation (CPU)"

    def __init__(
        self,
        wires=None,
        shots=None,
        *,
        min_abs_coeff=0.0,
        max_weight=None,
        max_terms=None,
        max_input_contributions=None,
        max_workspace_bytes=None,
        storage="hash",
        threads=1,
        allow_approximate_finite_diff=False,
        gradient_engine="auto",
        gradient_semantics="exact",
        max_gradient_terms=1_000_000,
        checkpoint_interval=None,
        product_prefix=0,
    ):
        if type(product_prefix) is not int or not 0 <= product_prefix <= 4096:
            raise ValueError("product_prefix must be an integer between 0 and 4096")
        if product_prefix and (
            min_abs_coeff != 0
            or max_weight is not None
            or gradient_semantics != "exact"
            or gradient_engine == "rewind"
        ):
            raise ValueError("product_prefix requires exact propagation and Cached Reverse")
        self.product_prefix = product_prefix
        if storage not in ("hash", "sorted"):
            raise ValueError("storage must be 'hash' or 'sorted'")
        if isinstance(threads, bool) or not isinstance(threads, int) or threads <= 0:
            raise ValueError("threads must be a positive integer")
        if shots is not None:
            raise ValueError("Finite shots are not supported")
        if not math.isfinite(min_abs_coeff) or min_abs_coeff < 0:
            raise ValueError("min_abs_coeff must be finite and non-negative")
        for name, value in (
            ("max_weight", max_weight),
            ("max_terms", max_terms),
            ("max_input_contributions", max_input_contributions),
            ("max_workspace_bytes", max_workspace_bytes),
        ):
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value < 0
            ):
                raise ValueError(f"{name} must be a non-negative integer")
        if max_weight is not None and max_weight > 512:
            raise ValueError("max_weight cannot exceed 512")
        if not isinstance(allow_approximate_finite_diff, bool):
            raise ValueError("allow_approximate_finite_diff must be a boolean")
        if gradient_semantics not in ("exact", "local_truncated", "approximate_rewind"):
            raise ValueError("Unknown gradient_semantics")
        if gradient_engine not in ("auto", "cached_reverse", "rewind"):
            raise ValueError("Unknown gradient_engine")
        if gradient_engine == "rewind" and gradient_semantics != "approximate_rewind":
            raise ValueError("Rewind requires approximate_rewind gradient semantics")
        if gradient_engine == "cached_reverse" and gradient_semantics == "approximate_rewind":
            raise ValueError("Approximate Rewind requires the rewind gradient engine")
        if (
            isinstance(max_gradient_terms, bool)
            or not isinstance(max_gradient_terms, int)
            or max_gradient_terms < 0
        ):
            raise ValueError("max_gradient_terms must be a non-negative integer")
        if checkpoint_interval is not None:
            if (
                isinstance(checkpoint_interval, bool)
                or not isinstance(checkpoint_interval, int)
                or not 1 <= checkpoint_interval <= np.iinfo(np.uintp).max
            ):
                raise ValueError("checkpoint_interval must be a positive native integer")
            if gradient_semantics == "approximate_rewind":
                raise ValueError("checkpoint_interval requires the Cached Reverse engine")
        super().__init__(wires=wires, shots=None)
        self.min_abs_coeff = float(min_abs_coeff)
        self.max_weight = max_weight
        self.max_terms = max_terms
        self.max_input_contributions = max_input_contributions
        self.max_workspace_bytes = max_workspace_bytes
        self.allow_approximate_finite_diff = allow_approximate_finite_diff
        self.gradient_semantics = gradient_semantics
        self.max_gradient_terms = max_gradient_terms
        self.checkpoint_interval = checkpoint_interval
        self.storage = storage
        self.threads = threads
        self._validated_transforms = {
            method: self._with_original_tape_validation(method)
            for method in (qml.gradients.param_shift, qml.gradients.finite_diff)
        }

    def _with_original_tape_validation(self, method):
        def expand(tape, *args, **kwargs):
            self._validate_tape(tape, differentiated=True)
            return method.expand_transform(tape, *args, **kwargs)

        def shifted(tape, *args, **kwargs):
            # Some transforms rebuild tapes with all parameters marked trainable.
            # Only clear the fixed inputs validated before expansion.
            tapes, postprocess = method.tape_transform(tape, *args, **kwargs)
            end = self.product_prefix + int(tape.operations[0].name == "BasisState")
            return tuple(
                t.copy(
                    trainable_params=[
                        i for i in t.trainable_params if t.par_info[i]["op_idx"] >= end
                    ]
                )
                for t in tapes
            ), postprocess

        # Transform differentiation runs device preprocessing inside the ML
        # boundary, also on shifted tapes. Validate before the outer expansion.
        return qml.transform(
            shifted if self.product_prefix else method.tape_transform,
            expand_transform=expand,
            classical_cotransform=method.classical_cotransform,
            final_transform=method.is_final_transform,
        )

    def setup_execution_config(self, config=None, circuit=None):
        """Select native first derivatives or leave explicit transforms to PennyLane."""
        self._validate_config(config)
        if circuit is not None:
            method = config.gradient_method if config is not None else None
            self._validate_tape(circuit, differentiated=method is not None)
        if config is not None and config.gradient_method in ("device", "best"):
            return replace(
                config,
                gradient_method="device",
                use_device_gradient=True,
                use_device_jacobian_product=bool(config.use_device_jacobian_product),
                grad_on_execution=bool(config.grad_on_execution),
            )
        if config is not None and config.gradient_method in self._validated_transforms:
            config = replace(
                config, gradient_method=self._validated_transforms[config.gradient_method]
            )
        return super().setup_execution_config(config, circuit)

    @property
    def _lossy(self):
        return self.min_abs_coeff > 0 or self.max_weight is not None

    def _validate_config(self, config):
        if config is None:
            return
        if config.device_options:
            raise ValueError("device_options are unsupported; configure limits on the device")
        if config.derivative_order != 1:
            raise ValueError("Only first-order derivatives are supported")
        method = config.gradient_method
        for original, validated in self._validated_transforms.items():
            if method is validated:
                method = original
                break
        if method is not None and config.mcm_config.mcm_method not in (None, "deferred"):
            raise ValueError("Mid-circuit measurement methods are unsupported")
        if method == "device" or (method == "best" and not self._lossy):
            if (
                self.gradient_semantics == "approximate_rewind"
                and config.use_device_jacobian_product
                and config.interface in (Interface.JAX, Interface.JAX_JIT)
            ):
                raise ValueError("Approximate Rewind does not support native JVP required by JAX")
            if config.use_device_gradient is False:
                raise ValueError("Native device differentiation requires use_device_gradient")
            if config.gradient_keyword_arguments:
                raise ValueError(
                    "Native device differentiation accepts no gradient keyword arguments"
                )
            if self.gradient_semantics == "exact" and self._lossy:
                raise ValueError("Exact gradients require lossless propagation")
            return
        if (
            config.use_device_gradient
            or config.use_device_jacobian_product
            or config.grad_on_execution
        ):
            raise ValueError("Native gradient flags require device differentiation")
        if method in ("finite-diff", qml.gradients.finite_diff):
            if config.gradient_keyword_arguments.get("n", 1) != 1:
                raise ValueError("Only first-order finite-diff derivatives are supported")
        elif method not in (None, "best", "parameter-shift", qml.gradients.param_shift):
            raise ValueError("Unsupported gradient method")
        if (
            self._lossy
            and method is not None
            and (
                not self.allow_approximate_finite_diff
                or method not in ("finite-diff", qml.gradients.finite_diff)
            )
        ):
            raise ValueError(
                "Lossy propagation requires explicit finite-diff opt-in or diff_method=None"
                " unless diff_method='device' with approximate gradient semantics"
            )

    def _validate_tape(self, tape, *, differentiated=False):
        if tape.shots:
            raise ValueError("Finite shots are not supported")
        if self.wires is not None:
            for wire in tape.wires:
                if wire not in self.wires:
                    raise ValueError(f"Tape wire {wire!r} is not on this device")
        if self.product_prefix:
            start = int(bool(tape.operations) and tape.operations[0].name == "BasisState")
            end = start + self.product_prefix
            if end > len(tape.operations) or any(
                op.name not in {"Hadamard", "RY"} for op in tape.operations[start:end]
            ):
                raise ValueError("product_prefix requires an initial H/RY sequence")

        for position, operation in enumerate(tape.operations):
            if operation.name == "BasisState":
                if position != 0:
                    raise ValueError("BasisState is only supported at circuit start")
                continue
            base = operation
            while base.name.startswith("Adjoint("):
                base = base.base
            if base.name not in _NATIVE_GATES | _DECOMPOSE:
                raise ValueError(f"Unsupported operation: {operation.name}")
            if base.name in _NOISE_CHANNELS:
                if operation.name != base.name:
                    raise ValueError(f"Unsupported operation: {operation.name}")
                if differentiated and self.gradient_semantics == "approximate_rewind":
                    raise ValueError("Approximate Rewind does not support noise channels")
                if base.name == "CorrelatedXXFlip":
                    if type(base) is not CorrelatedXXFlip:
                        raise ValueError(f"Unsupported operation: {operation.name}")
                    if qml.math.ndim(base.parameters[0]) != 0:
                        raise ValueError("Noise probability must be a real scalar")
        for measurement in tape.measurements:
            if isinstance(measurement, qml.measurements.ProbabilityMP):
                self._validate_probability(measurement, tape, differentiated)
                continue
            if isinstance(measurement, qml.measurements.VarianceMP):
                if differentiated:
                    raise ValueError("Variance measurements are forward-only; use diff_method=None")
                if self._lossy:
                    raise ValueError("Variance measurements require lossless propagation")
            elif not isinstance(measurement, qml.measurements.ExpectationMP):
                raise ValueError(
                    "Only analytic expectation, probability and variance are supported"
                )
            if measurement.obs is None or measurement.obs.pauli_rep is None:
                raise ValueError("Measurement requires an explicit Pauli-representable observable")
        all_parameters = tape.get_parameters(trainable_only=False)
        for index in tape.trainable_params:
            if index >= len(tape.par_info):
                raise ValueError("Invalid trainable parameter index")
            info = tape.par_info[index]
            if self.product_prefix and info["op_idx"] < end:
                raise ValueError("product_prefix must be non-trainable")
            if differentiated and info["op"].name == "BasisState":
                raise ValueError("Trainable BasisState is unsupported")
            if differentiated and info["op"].name in _NOISE_CHANNELS:
                raise ValueError("Trainable noise probability is unsupported")
            if info["op_idx"] >= len(tape.operations) and (
                differentiated or qml.math.requires_grad(all_parameters[index])
            ):
                raise ValueError("trainable observable coefficients are unsupported")

    def _validate_probability(self, measurement, tape, differentiated):
        if measurement.obs is not None or measurement.mv is not None:
            raise ValueError("Probabilities require a computational basis wire measurement")
        if differentiated and self.gradient_semantics == "approximate_rewind":
            raise ValueError("Approximate Rewind does not support probability derivatives")
        if self._lossy:
            raise ValueError("Probability measurements require lossless propagation")
        device_wires = self.wires if self.wires is not None else tape.wires
        width = len(measurement.wires or device_wires)
        if not 1 <= width <= _MAX_PROBABILITY_WIRES:
            raise ValueError(
                f"Probability measurements require between 1 and {_MAX_PROBABILITY_WIRES} wires"
            )

    def supports_derivatives(self, execution_config=None, circuit=None):
        """Report support for first-order native derivatives on eligible tapes."""
        config = execution_config or ExecutionConfig(gradient_method="best")
        if config.gradient_method not in ("device", "best"):
            return False
        if config.gradient_method == "best" and self._lossy:
            return False
        try:
            self._validate_config(config)
            if circuit is not None:
                self._validate_tape(circuit, differentiated=True)
        except ValueError:
            return False
        return True

    def supports_jvp(self, execution_config=None, circuit=None):
        return self.gradient_semantics != "approximate_rewind" and self.supports_derivatives(
            execution_config, circuit
        )

    def supports_vjp(self, execution_config=None, circuit=None):
        return self.supports_derivatives(execution_config, circuit)

    @qml.transform
    def _lower_native(tape, device):
        device._validate_tape(tape, differentiated=True)
        operations = []
        trainable = []
        original_index = 0
        lowered_index = 0
        old_trainable = set(tape.trainable_params)
        with qml.QueuingManager.stop_recording():
            for operation in tape.operations:
                count = len(operation.data)
                sources = [
                    index for index in range(count) if original_index + index in old_trainable
                ]
                if operation.name in _NATIVE_GATES or operation.name == "BasisState":
                    parts = [operation]
                    targets = sources
                else:
                    parts = device._expand_operation(operation)
                    # QNode's classical Jacobian maps these lowered coordinates back to
                    # the original arguments. Preserve explicit tape slots on native gates.
                    targets = range(sum(len(part.data) for part in parts)) if sources else ()
                operations.extend(parts)
                trainable.extend(lowered_index + index for index in targets)
                original_index += count
                lowered_index += sum(len(part.data) for part in parts)
        return (
            tape.copy(operations=operations, trainable_params=trainable),
        ), lambda results: results[0]

    @qml.transform
    def _validate_original_tape(tape, device):
        device._validate_tape(tape)
        return (tape,), lambda results: results[0]

    def preprocess_transforms(self, execution_config=None):
        """Lower native rotation parameters before PennyLane captures the classical Jacobian."""
        program = CompilePipeline()
        if execution_config is not None and execution_config.gradient_method == "device":
            program.add_transform(type(self)._lower_native, device=self)
        else:
            program.add_transform(type(self)._validate_original_tape, device=self)
        program.add_transform(qml.transforms.broadcast_expand)
        return program

    def _expand_operation(self, operation, depth=0):
        if operation.name in _NATIVE_GATES:
            return [operation]
        if operation.name.startswith("Adjoint(") and depth < 8:
            base = operation.base
            if base.name.startswith("Adjoint("):
                return self._expand_operation(base.base, depth + 1)
            if base.name in _CLIFFORD:
                if base.name == "S":
                    return [qml.adjoint(qml.S(wires=base.wires))]
                if base.name == "Adjoint(S)":
                    return [qml.S(wires=base.wires)]
                return [base]
            if base.name == "Identity":
                return [base]
            if base.name in _ROTATIONS:
                return [getattr(qml, base.name)(-base.parameters[0], wires=base.wires)]
            if base.name in _PAULI_ROTATIONS:
                if base.name == "PauliRot":
                    return [
                        qml.PauliRot(
                            -base.parameters[0],
                            base.hyperparameters["pauli_word"],
                            wires=base.wires,
                        )
                    ]
                return [getattr(qml, base.name)(-base.parameters[0], wires=base.wires)]
            if base.name == "GlobalPhase":
                return [qml.GlobalPhase(-base.parameters[0])]
            if base.name in _DECOMPOSE:
                expanded = []
                for part in reversed(base.decomposition()):
                    expanded.extend(self._expand_operation(qml.adjoint(part), depth + 1))
                return expanded
        if operation.name not in _DECOMPOSE or depth >= 8:
            raise ValueError(f"Unsupported operation: {operation.name}")
        expanded = []
        for part in operation.decomposition():
            expanded.extend(self._expand_operation(part, depth + 1))
            if len(expanded) > 1024:
                raise ValueError("Operation decomposition exceeds the gate limit")
        return expanded

    def _serialize(self, tape, *, differentiated=False, variance_plans=None, tape_index=0):
        if tape.shots:
            raise ValueError("Finite shots are not supported")
        if tape.batch_size is not None:
            raise ValueError("Broadcasted tapes must pass through device preprocessing")
        self._validate_tape(tape, differentiated=differentiated)
        wires = list(self.wires) if self.wires is not None else list(tape.wires)
        if not wires:
            raise ValueError("At least one wire is required")
        if len(wires) > 512:
            raise ValueError("At most 512 wires are supported")
        wire_map = {wire: index for index, wire in enumerate(wires)}
        one_wires = []
        gates = []
        gate_indices = []
        for index, operation in enumerate(tape.operations):
            gate_indices.append(len(gates))
            if operation.name == "BasisState":
                if index != 0:
                    raise ValueError("BasisState is only supported at circuit start")
                bits = list(operation.parameters[0])
                if len(bits) != len(operation.wires) or any(bit not in (0, 1) for bit in bits):
                    raise ValueError("Invalid BasisState bits")
                one_wires = [
                    wire_map[wire] for wire, bit in zip(operation.wires, bits, strict=True) if bit
                ]
                continue
            for part in self._expand_operation(operation):
                mapped = [wire_map[wire] for wire in part.wires]
                parameter = 0.0
                name = part.name
                if part.name in _ROTATIONS | _PAULI_ROTATIONS:
                    parameter = float(part.parameters[0])
                    if not math.isfinite(parameter):
                        raise ValueError("Rotation angle must be finite")
                elif name in _NOISE_CHANNELS:
                    parameter = noise_probability(part.parameters[0])
                # The lowered phase retains its trainable slot, but the native no-op
                # only needs that slot and the established zero payload.
                if name == "GlobalPhase" and not math.isfinite(float(part.parameters[0])):
                    raise ValueError("GlobalPhase parameter must be finite")
                if part.name == "PauliRot":
                    name = f"PauliRot:{part.hyperparameters['pauli_word']}"
                gates.append((name, mapped, parameter))
                if len(gates) > 4096:
                    raise ValueError("Circuit exceeds the serialized gate limit")
        observables = []
        for measurement in tape.measurements:
            if isinstance(measurement, qml.measurements.ProbabilityMP):
                measured_wires = measurement.wires or wires
                observables.extend(self._probability_observables(measured_wires, wire_map))
                continue
            sentence = measurement.obs.pauli_rep
            if isinstance(measurement, qml.measurements.VarianceMP):
                plan = self._variance_plan(
                    sentence,
                    measurement_index=len(observables),
                    tape_index=tape_index,
                )
                if variance_plans is not None:
                    variance_plans.append(plan)
                observables.extend(
                    self._serialize_terms({word: 1.0}, wire_map) for word in plan.words
                )
            else:
                observables.append(self._serialize_terms(sentence, wire_map))
        serialized = (len(wires), one_wires, gates, observables)
        if not differentiated:
            return serialized
        slots = []
        for index in tape.trainable_params:
            info = tape.par_info[index]
            if info["op"].name not in _ROTATIONS | _PAULI_ROTATIONS | {"GlobalPhase"}:
                raise ValueError("Native derivatives require preprocessed rotation parameters")
            slots.append(gate_indices[info["op_idx"]] - self.product_prefix)
        return serialized, slots

    @staticmethod
    def _real_coefficient(coefficient):
        value = complex(coefficient)
        if (
            not math.isfinite(value.real)
            or not math.isfinite(value.imag)
            or abs(value.imag) > 1e-12
        ):
            raise ValueError("Observable coefficients must be finite and real")
        return value.real

    def _check_input_contributions(self, count, *, measurement_index, tape_index):
        if self.max_input_contributions is not None and count > self.max_input_contributions:
            raise ResourceLimitError(
                "Observable exceeded max_input_contributions: "
                f"contributions={count} limit={self.max_input_contributions} "
                f"measurement_index={measurement_index} tape_index={tape_index} "
                "peak_workspace_bytes=unavailable"
            )

    def _serialize_terms(self, sentence, wire_map):
        terms = []
        for pauli_word, coefficient in sentence.items():
            letters = ["I"] * len(wire_map)
            for wire, letter in pauli_word.items():
                letters[wire_map[wire]] = letter
            terms.append(("".join(letters), self._real_coefficient(coefficient)))
        return terms

    def _variance_plan(self, sentence, *, measurement_index=0, tape_index=0):
        self._check_input_contributions(
            len(sentence),
            measurement_index=measurement_index,
            tape_index=tape_index,
        )
        if len(sentence) > _MAX_VARIANCE_TERMS:
            raise ValueError(f"Variance supports at most {_MAX_VARIANCE_TERMS} Pauli terms")
        coefficients = {word: self._real_coefficient(value) for word, value in sentence.items()}
        # The identity offset cancels from variance and can dwarf other terms.
        return VariancePlan({word: value for word, value in coefficients.items() if word and value})

    @staticmethod
    def _probability_observables(wires, wire_map):
        # Subset masks and output bit strings use the first requested wire as MSB.
        bits = tuple(1 << shift for shift in reversed(range(len(wires))))
        for mask in range(1, 1 << len(wires)):
            letters = ["I"] * len(wire_map)
            for wire, bit in zip(wires, bits, strict=True):
                if mask & bit:
                    letters[wire_map[wire]] = "Z"
            yield [("".join(letters), 1.0)]

    @staticmethod
    def _probability_transform(values):
        width = len(values).bit_length() - 1
        output = values / len(values)
        for shift in range(width):
            block = 1 << shift
            pairs = output.reshape(len(values) // (2 * block), 2, block, *values.shape[1:])
            low, high = pairs[:, 0].copy(), pairs[:, 1].copy()
            pairs[:, 0] = low + high
            pairs[:, 1] = low - high
        return output

    def _restore_measurements(
        self, tape, num_wires, native_values, *, derivative=False, variance_plans=()
    ):
        moments = iter(native_values)
        variances = iter(variance_plans)
        results = []
        for measurement in tape.measurements:
            if isinstance(measurement, qml.measurements.ProbabilityMP):
                width = len(measurement.wires) or num_wires
                values = np.array(tuple(islice(moments, (1 << width) - 1)), dtype=np.float64)
                identity = np.full_like(values[:1], 0.0 if derivative else 1.0)
                results.append(self._probability_transform(np.concatenate((identity, values))))
            elif isinstance(measurement, qml.measurements.VarianceMP):
                results.append(next(variances).evaluate(moments))
            else:
                results.append(next(moments))
        return results

    def _probability_cotangents(self, tape, num_wires, cotangents):
        grouped = (cotangents,) if len(tape.measurements) == 1 else cotangents
        if isinstance(grouped, np.ndarray) and grouped.ndim == 0:
            raise ValueError("Cotangent structure must match measurements")
        if not isinstance(grouped, (tuple, list, np.ndarray)) or len(grouped) != len(
            tape.measurements
        ):
            raise ValueError("Cotangent structure must match measurements")
        native = []
        for measurement, cotangent in zip(tape.measurements, grouped, strict=True):
            value = np.asarray(cotangent)
            if value.dtype.kind not in "biuf" or not np.all(np.isfinite(value)):
                raise ValueError("Cotangent values must be finite and real")
            if isinstance(measurement, qml.measurements.ProbabilityMP):
                width = len(measurement.wires) or num_wires
                if value.shape != (1 << width,):
                    raise ValueError("Cotangent shape must match the probability vector")
                native.extend(self._probability_transform(value)[1:])
            elif value.ndim == 0:
                native.append(float(value))
            else:
                raise ValueError("Cotangent shape must match the scalar expectation")
        return native

    def _propagation_options(self):
        return self.min_abs_coeff, self.max_weight, self.max_terms, self.max_input_contributions

    @staticmethod
    def _measurements(values):
        return values[0] if len(values) == 1 else tuple(values)

    def _record_execution(self, tape, serialized, values, stats, **diagnostics):
        self.tracker.update(
            simulations=1,
            executions=1,
            tape_executions=1,
            native_propagations=len(stats),
            native_gate_count=len(serialized[2]) - self.product_prefix,
            results=self._measurements(values),
            resources=tape.specs["resources"],
            pauli_stats=tuple(dict(zip(_STAT_NAMES, row, strict=True)) for row in stats),
            **diagnostics,
        )
        self.tracker.record()

    def _run_tape_jobs(self, jobs, tape_count, kernel):
        prefix = (self.product_prefix,)
        indexed_jobs = enumerate(jobs)

        # Tracker-visible calls keep completed-tape accounting on the caller.
        if self.tracker.active or self.threads == 1 or tape_count < 2:
            for tape_index, (tape, arguments, tail) in indexed_jobs:
                result = kernel(*arguments, self.threads, *tail, *prefix, tape_index)
                yield tape, arguments, result
            return

        def run(job):
            tape_index, (tape, arguments, tail) = job
            result = kernel(*arguments, 1, *tail, *prefix, tape_index)
            return tape, arguments, result

        # Lower Python tapes on the caller and queue at most one worker window.
        workers = min(tape_count, self.threads)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            while True:
                window = []
                preparation_error = None
                try:
                    window.extend(islice(indexed_jobs, workers))
                except Exception as error:
                    preparation_error = error
                yield from pool.map(run, window)
                if preparation_error is not None:
                    raise preparation_error
                if len(window) < workers:
                    break

    def shared_forward(self, suffix, angles, *, hadamard=False):
        """Return [batch, measurements] for one shared suffix after per-wire RY."""
        return self._shared(suffix, angles, hadamard, None)

    def shared_input_vjp(self, suffix, angles, cotangents, *, hadamard=False):
        """Return [B,N] input gradients without a reverse trace."""
        if cotangents is None:
            raise ValueError("Missing shared cotangents")
        return self._shared(suffix, angles, hadamard, cotangents, mode="input")

    def shared_vjp(self, suffix, angles, cotangents, *, hadamard=False, return_input_grad=False):
        """Sum weighted derivatives over samples, returning one entry per tape slot."""
        if cotangents is None:
            raise ValueError("Missing shared cotangents")
        if type(return_input_grad) is not bool:
            raise ValueError("return_input_grad must be boolean")
        return self._shared(
            suffix, angles, hadamard, cotangents, mode="joint" if return_input_grad else "legacy"
        )

    @staticmethod
    def _batch_matrix(data, columns):
        # Check leaves before NumPy can strip an autodiff scalar's metadata.
        def trainable(value):
            if isinstance(value, (tuple, list)):
                return any(trainable(item) for item in value)
            return qml.math.requires_grad(value)

        if trainable(data):
            raise ValueError("Shared batch inputs must be non-trainable")
        matrix = np.asarray(data)
        if (
            matrix.ndim != 2
            or not len(matrix)
            or matrix.shape[1] != columns
            or matrix.dtype.kind not in "iuf"
            or not np.isfinite(matrix).all()
        ):
            raise ValueError("Expected a finite real batch matrix with matching width")
        return matrix.astype(float).tolist()

    def _shared(self, suffix, angles, hadamard, cotangents, *, mode="legacy"):
        if (
            self.product_prefix
            or self._lossy
            or self.gradient_semantics != "exact"
            or self.storage != "hash"
        ):
            raise ValueError("Shared execution requires exact hash storage without product_prefix")
        if not isinstance(suffix, qml.tape.QuantumScript) or type(hadamard) is not bool:
            raise ValueError("Provide one shared tape and a boolean hadamard flag")
        if (
            not suffix.measurements
            or any(not isinstance(m, qml.measurements.ExpectationMP) for m in suffix.measurements)
            or any(op.name == "BasisState" for op in suffix.operations)
        ):
            raise ValueError("Shared execution requires expectations and no state preparation")
        (width, _, gates, obs), slots = self._serialize(suffix, differentiated=True)
        inputs = self._batch_matrix(angles, width)
        weights = None if cotangents is None else self._batch_matrix(cotangents, len(obs))
        if weights is not None and len(weights) != len(inputs):
            raise ValueError("Cotangent batch size mismatch")
        kernel = {
            "legacy": _core.shared_native,
            "input": _core.shared_input_native,
            "joint": _core.shared_joint_native,
        }[mode]
        values, grad, stats, peak, replay = kernel(
            width,
            gates,
            obs,
            slots,
            inputs,
            hadamard,
            weights,
            self._propagation_options(),
            (
                self.max_gradient_terms,
                self.threads,
                self.max_workspace_bytes,
                self.checkpoint_interval,
            ),
        )
        if self.tracker.active:
            sweeps = 0 if weights is None or mode == "input" else len(stats)
            self.tracker.update(
                batch_size=len(inputs),
                input_vjp_contractions=len(inputs) * len(stats) if mode != "legacy" else 0,
                native_gate_count=len(gates),
                native_propagations=len(stats),
                reverse_sweeps=sweeps,
                trace_builds=sweeps,
                recomputed_steps=replay,
                peak_workspace_bytes=peak,
                pauli_stats=tuple(dict(zip(_STAT_NAMES, row, strict=True)) for row in stats),
            )
            self.tracker.record()
        if mode == "joint":
            return np.asarray(values), np.asarray(grad)
        return np.asarray(values if weights is None or mode == "input" else grad)

    def execute(self, circuits, execution_config=None):
        """Evaluate primal tapes from preprocessing or a direct forward-only call."""
        self._validate_config(execution_config)
        single = isinstance(circuits, qml.tape.QuantumScript)
        tapes = (circuits,) if single else tuple(circuits)
        tracker_active = self.tracker.active
        kernel = _core.execute_native_with_stats if tracker_active else _core.execute_native

        def jobs():
            for tape_index, tape in enumerate(tapes):
                variances = []
                serialized = self._serialize(tape, variance_plans=variances, tape_index=tape_index)
                yield (
                    (tape, variances),
                    (*serialized, *self._propagation_options(), self.storage),
                    (self.max_workspace_bytes,),
                )

        results = []
        for (tape, variances), arguments, result in self._run_tape_jobs(jobs(), len(tapes), kernel):
            native_values = result[0] if tracker_active else result
            values = self._restore_measurements(
                tape, arguments[0], native_values, variance_plans=variances
            )
            if tracker_active:
                _, raw_stats, peak = result
                self._record_execution(
                    tape, arguments, values, raw_stats, peak_workspace_bytes=peak
                )
            results.append(self._measurements(values))
        if self.tracker.active:
            self.tracker.update(batches=1, batch_len=len(results))
            self.tracker.record()
        return results[0] if single else tuple(results)

    def _derivatives(self, circuits, config, *, kind, products=None, execute=False):
        config = config or ExecutionConfig(gradient_method="device")
        self._validate_config(config)
        if config.gradient_method not in ("device", "best") or not self.supports_derivatives(
            config
        ):
            raise ValueError("Native derivatives require device differentiation")
        if kind == "jvp" and not self.supports_jvp(config):
            raise ValueError("Approximate Rewind does not support JVP")

        single = isinstance(circuits, qml.tape.QuantumScript)
        tapes = (circuits,) if single else tuple(circuits)
        if kind == "derivative":
            vectors = (None,) * len(tapes)
        else:
            vectors = (products,) if single else tuple(products)
            if len(vectors) != len(tapes):
                raise ValueError("Derivative product batch must match circuit batch")

        def jobs():
            for tape, vector in zip(tapes, vectors, strict=True):
                serialized, slots = self._serialize(tape, differentiated=True)
                if kind == "vjp" and any(
                    isinstance(mp, qml.measurements.ProbabilityMP) for mp in tape.measurements
                ):
                    vector = self._probability_cotangents(tape, serialized[0], vector)
                elif kind != "derivative":
                    vector = np.asarray(vector)
                    if vector.dtype.kind not in "biuf" or vector.ndim > 1:
                        raise ValueError("Derivative products require real scalar or vector inputs")
                    vector = np.atleast_1d(vector).tolist()
                yield (
                    tape,
                    (
                        *serialized,
                        slots,
                        self._propagation_options(),
                        self.gradient_semantics,
                        self.max_gradient_terms,
                        vector if kind == "jvp" else None,
                        vector if kind == "vjp" else None,
                    ),
                    (self.max_workspace_bytes, self.tracker.active, self.checkpoint_interval),
                )

        values = []
        derivatives = []
        for tape, serialized, result in self._run_tape_jobs(
            jobs(), len(tapes), _core.differentiate_native
        ):
            forward, derivative, stats, boundary, rewind_stats, peak, recomputed = result
            forward = self._restore_measurements(tape, serialized[0], forward)
            values.append(self._measurements(forward))
            if kind == "vjp":
                vjp = np.asarray(derivative[0])
                if config.use_device_jacobian_product and config.interface in (
                    Interface.JAX,
                    Interface.JAX_JIT,
                ):
                    # PennyLane's JAX callback expects one leaf per tape parameter.
                    vjp = tuple(vjp)
                derivatives.append(vjp)
            else:
                restored = self._restore_measurements(
                    tape, serialized[0], derivative, derivative=True
                )
                rows = (
                    np.asarray(row).T
                    if isinstance(mp, qml.measurements.ProbabilityMP)
                    else [np.asarray(value) for value in row]
                    for mp, row in zip(tape.measurements, restored, strict=True)
                )
                derivatives.append(self._measurements([self._measurements(row) for row in rows]))
            if self.tracker.active:
                diagnostics = {
                    "near_truncation_boundary": tuple(boundary),
                    "peak_workspace_bytes": peak,
                }
                if self.checkpoint_interval is not None:
                    diagnostics["recomputed_steps"] = recomputed
                if rewind_stats:
                    diagnostics["rewind_stats"] = tuple(
                        dict(zip(_STAT_NAMES, row, strict=True)) for row in rewind_stats
                    )
                if execute:
                    self._record_execution(tape, serialized, forward, stats, **diagnostics)
                else:
                    self.tracker.update(**diagnostics)
                    self.tracker.record()

        if self.tracker.active:
            tracking_key = "derivatives" if kind == "derivative" else f"{kind}s"
            batch_key = f"{kind}_batches"
            if execute:
                batch_key = f"execute_and_{batch_key}"
            self.tracker.update(**{batch_key: 1, tracking_key: len(tapes)})
            self.tracker.record()
        output = derivatives[0] if single else tuple(derivatives)
        if execute:
            return (values[0] if single else tuple(values)), output
        return output

    def compute_derivatives(self, circuits, execution_config=None):
        return self._derivatives(circuits, execution_config, kind="derivative")

    def execute_and_compute_derivatives(self, circuits, execution_config=None):
        return self._derivatives(circuits, execution_config, kind="derivative", execute=True)

    def compute_jvp(self, circuits, tangents, execution_config=None):
        return self._derivatives(circuits, execution_config, kind="jvp", products=tangents)

    def execute_and_compute_jvp(self, circuits, tangents, execution_config=None):
        return self._derivatives(
            circuits, execution_config, kind="jvp", products=tangents, execute=True
        )

    def compute_vjp(self, circuits, cotangents, execution_config=None):
        return self._derivatives(circuits, execution_config, kind="vjp", products=cotangents)

    def execute_and_compute_vjp(self, circuits, cotangents, execution_config=None):
        return self._derivatives(
            circuits, execution_config, kind="vjp", products=cotangents, execute=True
        )
