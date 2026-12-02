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
_NOOPS = {"Identity", "GlobalPhase"}
_DECOMPOSE = {"Rot", "PhaseShift", "T", "Adjoint(T)", "SX", "Adjoint(SX)"}


class PauliPropagationDevice(Device):
    """CPU Pauli propagation for analytic expectation values."""

    name = "PennyLane Pauli Propagation (CPU)"

    def __init__(
        self, wires=None, shots=None, *, min_abs_coeff=0.0, allow_approximate_finite_diff=False
    ):
        if shots is not None:
            raise ValueError("Finite shots are not supported")
        if not math.isfinite(min_abs_coeff) or min_abs_coeff < 0:
            raise ValueError("min_abs_coeff must be finite and non-negative")
        super().__init__(wires=wires, shots=None)
        self.min_abs_coeff = float(min_abs_coeff)
        self.allow_approximate_finite_diff = bool(allow_approximate_finite_diff)

    def setup_execution_config(self, config=None, circuit=None):
        """Reject exact shift rules for a truncated serialized gate schedule."""
        if config is not None and config.derivative_order != 1:
            raise ValueError("Only first-order PennyLane gradient transforms are supported")
        if self.min_abs_coeff > 0 and config is not None and config.gradient_method is not None:
            if not (
                self.allow_approximate_finite_diff
                and config.gradient_method == qml.gradients.finite_diff
            ):
                raise ValueError(
                    "Lossy propagation requires explicit finite-diff opt-in or diff_method=None"
                )
        return super().setup_execution_config(config, circuit)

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
        if operation.name in _CLIFFORD | _ROTATIONS | _NOOPS:
            return [operation]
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
                if part.name in _ROTATIONS:
                    angle = float(part.parameters[0])
                    if not math.isfinite(angle):
                        raise ValueError("Rotation angle must be finite")
                gates.append((part.name, mapped, angle))
                if len(gates) > 4096:
                    raise ValueError("Circuit exceeds the serialized gate limit")
        observables = []
        for measurement in tape.measurements:
            if not isinstance(measurement, qml.measurements.ExpectationMP):
                raise ValueError("Only analytic expectation measurements are supported")
            sentence = measurement.obs.pauli_rep
            if sentence is None:
                raise ValueError("Observable has no Pauli representation")
            terms = []
            for pauli_word, coefficient in sentence.items():
                value = complex(coefficient)
                if abs(value.imag) > 1e-12 or not math.isfinite(value.real):
                    raise ValueError("Observable coefficients must be finite and real")
                letters = ["I"] * len(wires)
                for wire, letter in pauli_word.items():
                    letters[wire_map[wire]] = letter
                terms.append(("".join(letters), float(value.real)))
            observables.append(terms)
        return len(wires), one_wires, gates, observables

    def execute(self, circuits, execution_config=None):
        """Execute an analytic batch, preserving independent observable truncation."""
        del execution_config
        single = isinstance(circuits, qml.tape.QuantumScript)
        tapes = (circuits,) if single else circuits
        results = []
        for tape in tapes:
            serialized = self._serialize(tape)
            values = _core.execute_native(*serialized, self.min_abs_coeff)
            results.append(values[0] if len(values) == 1 else tuple(values))
        return results[0] if single else tuple(results)
