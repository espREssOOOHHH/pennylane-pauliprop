"""Analytic PennyLane Device for the native Pauli propagation core."""

import math

import pennylane as qml
from pennylane.devices import Device
from pennylane.transforms.core import CompilePipeline

from . import _core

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
_STAT_NAMES = (
    "discarded_l1",
    "discarded_l2_squared",
    "peak_terms",
    "generated_terms",
    "merged_terms",
    "discarded_terms",
)


class PauliPropagationDevice(Device):
    """CPU Pauli propagation for analytic expectation values."""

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
        allow_approximate_finite_diff=False,
    ):
        if shots is not None:
            raise ValueError("Finite shots are not supported")
        if not math.isfinite(min_abs_coeff) or min_abs_coeff < 0:
            raise ValueError("min_abs_coeff must be finite and non-negative")
        if max_workspace_bytes is not None:
            raise ValueError("max_workspace_bytes is unsupported")
        for name, value in (
            ("max_weight", max_weight),
            ("max_terms", max_terms),
            ("max_input_contributions", max_input_contributions),
        ):
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value < 0
            ):
                raise ValueError(f"{name} must be a non-negative integer")
        if max_weight is not None and max_weight > 512:
            raise ValueError("max_weight cannot exceed 512")
        if not isinstance(allow_approximate_finite_diff, bool):
            raise ValueError("allow_approximate_finite_diff must be a boolean")
        super().__init__(wires=wires, shots=None)
        self.min_abs_coeff = float(min_abs_coeff)
        self.max_weight = max_weight
        self.max_terms = max_terms
        self.max_input_contributions = max_input_contributions
        self.allow_approximate_finite_diff = allow_approximate_finite_diff

    def setup_execution_config(self, config=None, circuit=None):
        """Reject exact shift rules for a truncated serialized gate schedule."""
        self._validate_config(config)
        if circuit is not None:
            self._validate_tape(
                circuit, differentiated=config is not None and config.gradient_method is not None
            )
        return super().setup_execution_config(config, circuit)

    def _validate_config(self, config):
        if config is None:
            return
        if config.derivative_order != 1:
            raise ValueError("Only first-order PennyLane gradient transforms are supported")
        if (
            config.use_device_gradient
            or config.use_device_jacobian_product
            or config.grad_on_execution
        ):
            raise ValueError("Native gradients are unavailable in M3")
        method = config.gradient_method
        if method in {"device", "backprop", "adjoint"}:
            raise ValueError("Native or backprop gradients are unavailable in M3")
        if method in ("finite-diff", qml.gradients.finite_diff):
            if config.gradient_keyword_arguments.get("n", 1) != 1:
                raise ValueError("Only first-order finite-diff derivatives are supported")
        elif method not in (None, "best", "parameter-shift", qml.gradients.param_shift):
            raise ValueError("Unsupported gradient method in M3")
        if (self.min_abs_coeff > 0 or self.max_weight is not None) and method is not None:
            if not self.allow_approximate_finite_diff or method not in (
                "finite-diff",
                qml.gradients.finite_diff,
            ):
                raise ValueError(
                    "Lossy propagation requires explicit finite-diff opt-in or diff_method=None"
                )

    def _validate_tape(self, tape, *, differentiated=False):
        if tape.shots:
            raise ValueError("Finite shots are not supported")
        if self.wires is not None:
            for wire in tape.wires:
                if wire not in self.wires:
                    raise ValueError(f"Tape wire {wire!r} is not on this device")
        for position, operation in enumerate(tape.operations):
            if operation.name == "BasisState":
                if position != 0:
                    raise ValueError("BasisState is only supported at circuit start")
                continue
            base = operation
            while base.name.startswith("Adjoint("):
                base = base.base
            if base.name not in _CLIFFORD | _ROTATIONS | _PAULI_ROTATIONS | _NOOPS | _DECOMPOSE:
                raise ValueError(f"Unsupported operation: {operation.name}")
        for measurement in tape.measurements:
            if not isinstance(measurement, qml.measurements.ExpectationMP):
                raise ValueError("Only analytic expectation measurements are supported")
            if measurement.obs is None or measurement.obs.pauli_rep is None:
                raise ValueError("Expectation requires an explicit Pauli-representable observable")
        all_parameters = tape.get_parameters(trainable_only=False)
        for index in tape.trainable_params:
            if index >= len(tape.par_info):
                raise ValueError("Invalid trainable parameter index")
            info = tape.par_info[index]
            if info["op_idx"] >= len(tape.operations) and (
                differentiated or qml.math.requires_grad(all_parameters[index])
            ):
                raise ValueError("trainable observable coefficients are unsupported")

    def supports_derivatives(self, execution_config=None, circuit=None):
        """Native derivatives begin in M4; M3 uses PennyLane transforms."""
        return False

    def supports_jvp(self, execution_config=None, circuit=None):
        return False

    def supports_vjp(self, execution_config=None, circuit=None):
        return False

    def preprocess_transforms(self, execution_config=None):
        """Expand broadcasted tapes before scalar native serialization."""
        del execution_config
        program = CompilePipeline()
        program.add_transform(qml.transforms.broadcast_expand)
        return program

    def _expand_operation(self, operation, depth=0):
        if operation.name == "GlobalPhase":
            if not math.isfinite(float(operation.parameters[0])):
                raise ValueError("GlobalPhase parameter must be finite")
        if operation.name in _CLIFFORD | _ROTATIONS | _PAULI_ROTATIONS | _NOOPS:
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
                return self._expand_operation(qml.GlobalPhase(-base.parameters[0]), depth + 1)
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

    def _serialize(self, tape):
        if tape.shots:
            raise ValueError("Finite shots are not supported")
        if tape.batch_size is not None:
            raise ValueError("Broadcasted tapes must pass through device preprocessing")
        self._validate_tape(tape)
        wires = list(self.wires) if self.wires is not None else list(tape.wires)
        if not wires:
            raise ValueError("At least one wire is required")
        if len(wires) > 512:
            raise ValueError("At most 512 wires are supported")
        wire_map = {wire: index for index, wire in enumerate(wires)}
        one_wires = []
        gates = []
        for index, operation in enumerate(tape.operations):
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
                angle = 0.0
                name = part.name
                if part.name in _ROTATIONS | _PAULI_ROTATIONS:
                    angle = float(part.parameters[0])
                    if not math.isfinite(angle):
                        raise ValueError("Rotation angle must be finite")
                if part.name == "PauliRot":
                    name = f"PauliRot:{part.hyperparameters['pauli_word']}"
                gates.append((name, mapped, angle))
                if len(gates) > 4096:
                    raise ValueError("Circuit exceeds the serialized gate limit")
        observables = []
        for measurement in tape.measurements:
            if not isinstance(measurement, qml.measurements.ExpectationMP):
                raise ValueError("Only analytic expectation measurements are supported")
            if measurement.obs is None:
                raise ValueError("Expectation requires an explicit Pauli-representable observable")
            sentence = measurement.obs.pauli_rep
            if sentence is None:
                raise ValueError("Observable has no Pauli representation")
            if (
                self.max_input_contributions is not None
                and len(sentence) > self.max_input_contributions
            ):
                raise ValueError("max_input_contributions exceeded by Pauli representation")
            terms = []
            for pauli_word, coefficient in sentence.items():
                value = complex(coefficient)
                if (
                    not math.isfinite(value.real)
                    or not math.isfinite(value.imag)
                    or abs(value.imag) > 1e-12
                ):
                    raise ValueError("Observable coefficients must be finite and real")
                letters = ["I"] * len(wires)
                for wire, letter in pauli_word.items():
                    letters[wire_map[wire]] = letter
                terms.append(("".join(letters), float(value.real)))
            observables.append(terms)
        return len(wires), one_wires, gates, observables

    def execute(self, circuits, execution_config=None):
        """Execute an analytic batch, preserving independent observable truncation."""
        self._validate_config(execution_config)
        single = isinstance(circuits, qml.tape.QuantumScript)
        tapes = (circuits,) if single else circuits
        results = []
        for tape in tapes:
            serialized = self._serialize(tape)
            arguments = (
                *serialized,
                self.min_abs_coeff,
                self.max_weight,
                self.max_terms,
                self.max_input_contributions,
            )
            if self.tracker.active:
                values, raw_stats = _core.execute_native_with_stats(*arguments)
            else:
                values = _core.execute_native(*arguments)
            result = values[0] if len(values) == 1 else tuple(values)
            results.append(result)
            if self.tracker.active:
                self.tracker.update(
                    simulations=1,
                    executions=1,
                    tape_executions=1,
                    native_propagations=len(values),
                    native_gate_count=len(serialized[2]),
                    results=result,
                    resources=tape.specs["resources"],
                    pauli_stats=tuple(
                        dict(zip(_STAT_NAMES, stats, strict=True)) for stats in raw_stats
                    ),
                )
                self.tracker.record()
        if self.tracker.active:
            self.tracker.update(batches=1, batch_len=len(results))
            self.tracker.record()
        return results[0] if single else tuple(results)
