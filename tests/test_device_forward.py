"""Public M3 device execution contract."""

import numpy as np
import pennylane as qml
import pytest
from pennylane_pauliprop import ResourceLimitError


def test_qnode_exact_forward_matches_default_qubit():
    ours = qml.device("pauliprop.cpu", wires=["left", "right"])
    reference = qml.device("default.qubit", wires=["left", "right"])

    def circuit():
        qml.RX(0.37, wires="left")
        qml.CNOT(wires=["left", "right"])
        return qml.expval(qml.Z("right"))

    assert qml.QNode(circuit, ours)() == pytest.approx(qml.QNode(circuit, reference)())


def test_basis_state_and_independent_measurements():
    device = qml.device("pauliprop.cpu", wires=[0, 1])

    @qml.qnode(device)
    def circuit():
        qml.BasisState([1, 0], wires=[0, 1])
        qml.RY(0.2, wires=1)
        return qml.expval(qml.Z(0)), qml.expval(qml.Z(1))

    assert circuit() == pytest.approx((-1.0, qml.math.cos(0.2)))


def test_unsupported_shots_and_measurements_fail():
    with pytest.raises(ValueError):
        qml.device("pauliprop.cpu", wires=1, shots=100)
    device = qml.device("pauliprop.cpu", wires=1)
    tape = qml.tape.QuantumScript([qml.RX(0.1, wires=0)], [qml.probs(op=qml.X(0))])
    with pytest.raises(ValueError, match="computational basis"):
        device.execute((tape,))


@pytest.mark.parametrize("method", ["parameter-shift", "finite-diff"])
def test_exact_gradients_use_pennylane_transforms(method):
    device = qml.device("pauliprop.cpu", wires=1)

    @qml.qnode(device, diff_method=method)
    def circuit(theta):
        qml.RY(theta, wires=0)
        return qml.expval(qml.Z(0))

    theta = qml.numpy.array(0.2, requires_grad=True)
    assert qml.grad(circuit)(theta) == pytest.approx(-qml.math.sin(0.2), abs=1e-6)
    from pennylane.devices import ExecutionConfig

    config = ExecutionConfig(gradient_method=method)
    assert device.supports_derivatives(config) is False
    assert device.supports_jvp(config) is False
    assert device.supports_vjp(config) is False


def test_approximate_schedule_preserves_zero_rotation_step():
    device = qml.device("pauliprop.cpu", wires=1, min_abs_coeff=0.1)
    observable = qml.s_prod(0.05, qml.Z(0))
    identity = qml.tape.QuantumScript([qml.Identity(wires=0)], [qml.expval(observable)])
    zero_rotation = qml.tape.QuantumScript([qml.RX(0.0, wires=0)], [qml.expval(observable)])
    assert device.execute(identity) == pytest.approx(0.05)
    assert device.execute(zero_rotation) == pytest.approx(0.0)


def test_real_pauli_sum_and_shared_parameter_match_default_qubit():
    ours = qml.device("pauliprop.cpu", wires=["a", 7])
    reference = qml.device("default.qubit", wires=["a", 7])

    def circuit(theta):
        qml.RX(theta, wires="a")
        qml.RY(theta, wires=7)
        return qml.expval(0.4 * qml.Z("a") + 0.2 * qml.Z(7))

    expected = qml.QNode(circuit, reference)(0.31)
    assert qml.QNode(circuit, ours)(0.31) == pytest.approx(expected)


def test_rot_decomposition_matches_default_qubit():
    ours = qml.device("pauliprop.cpu", wires=1)
    reference = qml.device("default.qubit", wires=1)

    def circuit(theta):
        qml.Rot(theta, 0.2, -0.3, wires=0)
        qml.PhaseShift(0.1, wires=0)
        return qml.expval(qml.Z(0))

    assert qml.QNode(circuit, ours)(0.4) == pytest.approx(qml.QNode(circuit, reference)(0.4))


def test_unsupported_operation_is_explicit():
    device = qml.device("pauliprop.cpu", wires=1)
    tape = qml.tape.QuantumScript(
        [qml.QubitUnitary([[0, 1], [1, 0]], wires=0)], [qml.expval(qml.Z(0))]
    )
    with pytest.raises(ValueError, match="Unsupported operation"):
        device.execute(tape)


def test_lossy_gradient_policy_requires_finite_difference_opt_in():
    lossy = qml.device("pauliprop.cpu", wires=1, min_abs_coeff=0.1)

    @qml.qnode(lossy, diff_method="best")
    def unsupported(theta):
        qml.RY(theta, wires=0)
        return qml.expval(qml.Z(0))

    with pytest.raises(ValueError, match="finite-diff opt-in"):
        unsupported(0.2)

    allowed = qml.device(
        "pauliprop.cpu", wires=1, min_abs_coeff=0.1, allow_approximate_finite_diff=True
    )

    @qml.qnode(allowed, diff_method="finite-diff")
    def approximate(theta):
        qml.RY(theta, wires=0)
        return qml.expval(qml.Z(0))

    theta = qml.numpy.array(0.2, requires_grad=True)
    assert qml.grad(approximate)(theta) == pytest.approx(-qml.math.sin(0.2), abs=1e-6)


def test_weight_truncation_uses_lossy_gradient_policy():
    from pennylane.devices import ExecutionConfig

    device = qml.device("pauliprop.cpu", wires=2, max_weight=1)
    tape = qml.tape.QuantumScript([qml.RY(0.2, wires=0)], [qml.expval(qml.Z(0))])
    for method in ("best", "parameter-shift", qml.gradients.param_shift):
        with pytest.raises(ValueError, match="finite-diff opt-in"):
            device.execute(tape, ExecutionConfig(gradient_method=method))

    allowed = qml.device("pauliprop.cpu", wires=2, max_weight=1, allow_approximate_finite_diff=True)

    @qml.qnode(allowed, diff_method="finite-diff")
    def circuit(theta):
        qml.RY(theta, wires=0)
        return qml.expval(qml.Z(0))

    theta = qml.numpy.array(0.2, requires_grad=True)
    assert qml.grad(circuit)(theta) == pytest.approx(-qml.math.sin(0.2), abs=1e-6)


def test_unsupported_initialization_and_sampling_are_rejected():
    device = qml.device("pauliprop.cpu", wires=1)
    late_basis = qml.tape.QuantumScript(
        [qml.RX(0.2, wires=0), qml.BasisState([1], wires=0)], [qml.expval(qml.Z(0))]
    )
    with pytest.raises(ValueError, match="circuit start"):
        device.execute(late_basis)
    state_prep = qml.tape.QuantumScript(
        [qml.StatePrep([1.0, 0.0], wires=0)], [qml.expval(qml.Z(0))]
    )
    with pytest.raises(ValueError, match="Unsupported operation"):
        device.execute(state_prep)
    samples = qml.tape.QuantumScript([], [qml.sample(wires=0)], shots=10)
    with pytest.raises(ValueError, match="Finite shots"):
        device.execute(samples)


def test_parameter_broadcast_restores_result_shape():
    ours = qml.device("pauliprop.cpu", wires=1)
    reference = qml.device("default.qubit", wires=1)

    def circuit(theta):
        qml.RY(theta, wires=0)
        return qml.expval(qml.Z(0))

    angles = qml.numpy.array([0.1, 0.4, -0.7])
    actual = qml.QNode(circuit, ours)(angles)
    expected = qml.QNode(circuit, reference)(angles)
    assert actual == pytest.approx(expected)


@pytest.mark.parametrize("method", ["best", "parameter-shift", "finite-diff"])
def test_trainable_observable_is_rejected_before_gradient_transform(method):
    device = qml.device("pauliprop.cpu", wires=1)

    @qml.qnode(device, diff_method=method)
    def circuit(coefficient):
        qml.RY(0.3, wires=0)
        return qml.expval(qml.s_prod(coefficient, qml.Z(0)))

    with pytest.raises(ValueError, match="trainable observable"):
        qml.grad(circuit)(qml.numpy.array(0.5, requires_grad=True))


def test_unknown_identity_wire_is_rejected():
    device = qml.device("pauliprop.cpu", wires=[0])
    tape = qml.tape.QuantumScript([], [qml.expval(qml.Identity(wires=99))])
    with pytest.raises(ValueError, match="wire"):
        device.execute(tape)


def test_low_level_lossy_config_is_checked():
    from pennylane.devices import ExecutionConfig

    device = qml.device("pauliprop.cpu", wires=1, min_abs_coeff=0.1)
    tape = qml.tape.QuantumScript([qml.RY(0.2, wires=0)], [qml.expval(qml.Z(0))])
    with pytest.raises(ValueError, match="finite-diff"):
        device.execute(tape, ExecutionConfig(gradient_method="parameter-shift"))
    with pytest.raises(ValueError, match="Native"):
        device.execute(tape, ExecutionConfig(use_device_gradient=True))


@pytest.mark.parametrize("gate", [qml.T, qml.SX])
def test_allowlisted_adjoint_matches_default_qubit(gate):
    ours = qml.device("pauliprop.cpu", wires=1)
    reference = qml.device("default.qubit", wires=1)

    def circuit():
        qml.H(0)
        qml.adjoint(gate(0))
        return qml.expval(qml.Y(0))

    assert qml.QNode(circuit, ours)() == pytest.approx(qml.QNode(circuit, reference)())


def test_invalid_global_phase_is_rejected():
    device = qml.device("pauliprop.cpu", wires=1)
    tape = qml.tape.QuantumScript([qml.GlobalPhase(float("nan"))], [qml.expval(qml.Z(0))])
    with pytest.raises(ValueError, match="finite"):
        device.execute(tape)


@pytest.mark.parametrize("method", ["best", "parameter-shift", "finite-diff"])
def test_shared_nonlinear_rot_gradient_matches_default_qubit(method):
    ours = qml.device("pauliprop.cpu", wires=1)
    reference = qml.device("default.qubit", wires=1)

    def function(device):
        @qml.qnode(device, diff_method=method)
        def circuit(x):
            qml.Rot(2 * x, x * x, -x, wires=0)
            qml.RY(x, wires=0)
            return qml.expval(qml.X(0))

        return circuit

    x = qml.numpy.array(0.31, requires_grad=True)
    assert qml.grad(function(ours))(x) == pytest.approx(qml.grad(function(reference))(x), abs=1e-5)


def test_fixed_observable_coefficient_is_allowed():
    device = qml.device("pauliprop.cpu", wires=1)

    @qml.qnode(device, diff_method="best")
    def circuit(x):
        qml.RY(x, wires=0)
        return qml.expval(0.4 * qml.Z(0))

    x = qml.numpy.array(0.2, requires_grad=True)
    assert qml.grad(circuit)(x) == pytest.approx(-0.4 * qml.math.sin(0.2))


def test_explicit_numeric_observable_trainable_slot_is_rejected_before_transforms():
    from pennylane.devices import ExecutionConfig

    device = qml.device("pauliprop.cpu", wires=1)
    tape = qml.tape.QuantumScript([], [qml.expval(0.4 * qml.Z(0))], trainable_params=[0])
    with pytest.raises(ValueError, match="trainable observable"):
        device.setup_execution_config(ExecutionConfig(gradient_method="finite-diff"), tape)
    assert device.execute(tape) == pytest.approx(0.4)
    with pytest.raises(ValueError, match="trainable observable"):
        qml.execute((tape,), device, diff_method="finite-diff")
    assert qml.execute((tape,), device, diff_method=None) == pytest.approx((0.4,))


@pytest.mark.parametrize("invalid", ["False", "0", 1, None])
def test_approximate_finite_diff_opt_in_requires_bool(invalid):
    with pytest.raises(ValueError, match="boolean"):
        qml.device(
            "pauliprop.cpu",
            wires=1,
            min_abs_coeff=0.1,
            allow_approximate_finite_diff=invalid,
        )


@pytest.mark.parametrize("method", ["finite-diff", qml.gradients.finite_diff])
def test_finite_diff_order_is_first_order_only(method):
    from pennylane.devices import ExecutionConfig

    device = qml.device("pauliprop.cpu", wires=1)
    with pytest.raises(ValueError, match="first-order"):
        device.setup_execution_config(
            ExecutionConfig(
                gradient_method=method,
                gradient_keyword_arguments={"n": 2, "approx_order": 2},
            )
        )
    device.setup_execution_config(
        ExecutionConfig(
            gradient_method=method,
            gradient_keyword_arguments={"n": 1, "approx_order": 2},
        )
    )


def test_qnode_rejects_second_order_finite_diff_recipe():
    device = qml.device("pauliprop.cpu", wires=1)

    @qml.qnode(
        device,
        diff_method="finite-diff",
        gradient_kwargs={"n": 2, "h": 1e-3, "strategy": "center", "approx_order": 2},
    )
    def circuit(theta):
        qml.RY(theta, wires=0)
        return qml.expval(qml.Z(0))

    with pytest.raises(ValueError, match="first-order"):
        qml.grad(circuit)(qml.numpy.array(0.3, requires_grad=True))


@pytest.mark.parametrize(
    "gate",
    [
        lambda theta: qml.PauliRot(theta, "XY", wires=[0, 1]),
        lambda theta: qml.MultiRZ(theta, wires=[0, 1]),
        lambda theta: qml.IsingXX(theta, wires=[0, 1]),
        lambda theta: qml.IsingYY(theta, wires=[0, 1]),
        lambda theta: qml.IsingZZ(theta, wires=[0, 1]),
    ],
)
def test_native_multiwire_rotations_match_default_qubit_forward_and_gradient(gate):
    ours = qml.device("pauliprop.cpu", wires=2)
    reference = qml.device("default.qubit", wires=2)

    def function(device):
        @qml.qnode(device, diff_method="parameter-shift")
        def circuit(theta):
            qml.RY(0.3, wires=0)
            qml.RX(-0.4, wires=1)
            gate(theta)
            return qml.expval(qml.Z(0) + 0.2 * (qml.X(0) @ qml.Y(1)))

        return circuit

    angle = qml.numpy.array(0.37, requires_grad=True)
    actual, expected = function(ours), function(reference)
    assert actual(angle) == pytest.approx(expected(angle), abs=1e-10)
    assert qml.grad(actual)(angle) == pytest.approx(qml.grad(expected)(angle), abs=1e-8)


@pytest.mark.parametrize(
    "gate",
    [
        lambda theta: qml.PauliRot(theta, "XI", wires=[0, 1]),
        lambda theta: qml.MultiRZ(theta, wires=[0, 1]),
        lambda theta: qml.IsingXX(theta, wires=[0, 1]),
        lambda theta: qml.IsingYY(theta, wires=[0, 1]),
        lambda theta: qml.IsingZZ(theta, wires=[0, 1]),
    ],
)
def test_adjoint_multiwire_rotations_match_default_qubit(gate):
    ours = qml.device("pauliprop.cpu", wires=2)
    reference = qml.device("default.qubit", wires=2)

    def circuit():
        qml.RY(0.3, wires=0)
        qml.RX(-0.4, wires=1)
        qml.adjoint(gate(0.37))
        return qml.expval(qml.Y(0) @ qml.Z(1))

    assert qml.QNode(circuit, ours)() == pytest.approx(qml.QNode(circuit, reference)(), abs=1e-10)


@pytest.mark.parametrize("gate", [qml.U1, qml.U2, qml.U3])
def test_u_gate_decomposition_matches_default_qubit(gate):
    angles = {qml.U1: (0.37,), qml.U2: (0.2, -0.3), qml.U3: (0.3, 0.2, -0.4)}[gate]
    ours = qml.device("pauliprop.cpu", wires=1)
    reference = qml.device("default.qubit", wires=1)

    def circuit():
        qml.H(0)
        gate(*angles, wires=0)
        return qml.expval(qml.Y(0))

    assert qml.QNode(circuit, ours)() == pytest.approx(qml.QNode(circuit, reference)())


def test_direct_config_rejects_incompatible_flags_and_higher_order():
    from pennylane.devices import ExecutionConfig

    device = qml.device("pauliprop.cpu", wires=1)
    tape = qml.tape.QuantumScript([], [qml.expval(qml.Z(0))])
    for config in (
        ExecutionConfig(gradient_method="device", use_device_gradient=False),
        ExecutionConfig(use_device_gradient=True),
        ExecutionConfig(use_device_jacobian_product=True),
        ExecutionConfig(grad_on_execution=True),
    ):
        with pytest.raises(ValueError, match="Native"):
            device.execute(tape, config)
    with pytest.raises(ValueError, match="first-order"):
        device.execute(tape, ExecutionConfig(derivative_order=2))


def test_dynamic_and_fixed_wire_bounds():
    dynamic = qml.device("pauliprop.cpu")
    tape = qml.tape.QuantumScript([], [qml.expval(qml.Identity(99))])
    assert dynamic.execute(tape) == pytest.approx(1.0)
    fixed = qml.device("pauliprop.cpu", wires=[0])
    with pytest.raises(ValueError, match="wire"):
        fixed.execute(tape)
    over = qml.device("pauliprop.cpu", wires=513)
    with pytest.raises(ValueError, match="512"):
        over.execute(qml.tape.QuantumScript([], [qml.expval(qml.Identity(0))]))


def test_approximate_trainable_coefficient_rejected():
    device = qml.device(
        "pauliprop.cpu", wires=1, min_abs_coeff=0.01, allow_approximate_finite_diff=True
    )

    @qml.qnode(device, diff_method="finite-diff")
    def circuit(c):
        return qml.expval(qml.s_prod(c, qml.Z(0)))

    with pytest.raises(ValueError, match="trainable observable"):
        qml.grad(circuit)(qml.numpy.array(0.2, requires_grad=True))


def test_device_resource_limits_reach_native_core():
    device = qml.device("pauliprop.cpu", wires=1, max_terms=0)
    tape = qml.tape.QuantumScript([], [qml.expval(qml.Z(0))])
    with pytest.raises(RuntimeError, match="max_terms"):
        device.execute(tape)
    for name in ("max_terms", "max_input_contributions", "max_weight", "max_workspace_bytes"):
        with pytest.raises(ValueError):
            qml.device("pauliprop.cpu", wires=1, **{name: -1})


def test_python_contribution_limit_counts_canonical_pauli_entries():
    device = qml.device("pauliprop.cpu", wires=1, max_input_contributions=1)
    combined = qml.tape.QuantumScript([], [qml.expval(0.4 * qml.Z(0) + 0.6 * qml.Z(0))])
    assert device.execute(combined) == pytest.approx(1.0)
    distinct = qml.tape.QuantumScript([], [qml.expval(qml.Z(0) + qml.X(0))])
    with pytest.raises(ResourceLimitError, match="max_input_contributions"):
        device.execute(distinct)


def test_heterogeneous_tape_batch_and_broadcast_measurements():
    device = qml.device("pauliprop.cpu", wires=2)
    tapes = (
        qml.tape.QuantumScript([qml.RY(0.2, 0)], [qml.expval(qml.Z(0))]),
        qml.tape.QuantumScript([qml.RY(0.4, 1)], [qml.expval(qml.Z(0)), qml.expval(qml.Z(1))]),
    )
    results = device.execute(tapes)
    assert isinstance(results, tuple) and len(results) == 2
    assert results[0] == pytest.approx(qml.math.cos(0.2))
    assert results[1] == pytest.approx((1.0, qml.math.cos(0.4)))

    @qml.qnode(device)
    def broadcast(theta):
        qml.RY(theta, 0)
        return qml.expval(qml.Z(0)), qml.expval(qml.Z(1))

    result = broadcast(qml.numpy.array([0.1, 0.2, 0.3]))
    assert len(result) == 2
    assert result[0] == pytest.approx(qml.numpy.cos([0.1, 0.2, 0.3]))
    assert result[1] == pytest.approx([1.0, 1.0, 1.0])
    raw = qml.tape.QuantumScript([qml.RY(qml.numpy.array([0.1, 0.2]), 0)], [qml.expval(qml.Z(0))])
    with pytest.raises(ValueError, match="preprocessing"):
        device.execute(raw)


def test_nan_imaginary_observable_is_rejected():
    device = qml.device("pauliprop.cpu", wires=1)
    tape = qml.tape.QuantumScript([], [qml.expval(qml.s_prod(complex(1, float("nan")), qml.Z(0)))])
    with pytest.raises(ValueError, match="finite and real"):
        device.execute(tape)


def test_lossy_finite_diff_uses_same_serialized_schedule(monkeypatch):
    from pennylane_pauliprop import _core

    original = _core.execute_native
    schedules = []

    def recorded(*args):
        schedules.append(tuple(gate[0] for gate in args[2]))
        return original(*args)

    monkeypatch.setattr(_core, "execute_native", recorded)
    device = qml.device(
        "pauliprop.cpu", wires=1, min_abs_coeff=0.01, allow_approximate_finite_diff=True
    )

    def function(diff_method):
        @qml.qnode(device, diff_method=diff_method)
        def circuit(theta):
            qml.Rot(2 * theta, theta * theta, -theta, 0)
            qml.RY(theta, 0)
            return qml.expval(qml.X(0) + 0.2 * qml.Z(0))

        return circuit

    differentiable = function("finite-diff")
    forward = function(None)
    theta = qml.numpy.array(0.31, requires_grad=True)
    derivative = qml.grad(differentiable)(theta)
    h = 1e-5
    central = (forward(0.31 + h) - forward(0.31 - h)) / (2 * h)
    assert derivative == pytest.approx(central, abs=1e-5)
    assert len(set(schedules)) == 1
    assert schedules[0] == ("RZ", "RY", "RZ", "RY")


def test_fixed_coefficient_vqe_smoke_matches_default_qubit():
    hamiltonian = 0.7 * qml.Z(0) + 0.2 * qml.Z(1) + 0.1 * (qml.X(0) @ qml.X(1))

    def energy(device):
        @qml.qnode(device, diff_method="parameter-shift")
        def circuit(theta):
            qml.RY(theta, 0)
            qml.CNOT([0, 1])
            return qml.expval(hamiltonian)

        return circuit

    ours = energy(qml.device("pauliprop.cpu", wires=2))
    reference = energy(qml.device("default.qubit", wires=2))
    theta = qml.numpy.array(0.37, requires_grad=True)
    assert ours(theta) == pytest.approx(reference(theta), abs=1e-12)
    assert qml.grad(ours)(theta) == pytest.approx(qml.grad(reference)(theta), abs=1e-10)
    updated = theta - 0.1 * qml.grad(ours)(theta)
    assert ours(updated) < ours(theta)


@pytest.mark.parametrize(
    "measurement",
    [
        lambda: qml.sample(wires=0),
        lambda: qml.counts(wires=0),
        lambda: qml.state(),
        lambda: qml.density_matrix(wires=0),
        lambda: qml.vn_entropy(wires=0),
    ],
)
def test_unsupported_measurement_matrix(measurement):
    device = qml.device("pauliprop.cpu", wires=1)
    tape = qml.tape.QuantumScript([], [measurement()])
    with pytest.raises(ValueError, match="expectation"):
        device.execute(tape)


@pytest.mark.parametrize("size", [1, 3])
def test_broadcast_jacobian_is_explicitly_unsupported(size):
    device = qml.device("pauliprop.cpu", wires=1)

    @qml.qnode(device, diff_method="parameter-shift")
    def circuit(theta):
        qml.RY(theta, wires=0)
        return qml.expval(qml.Z(0))

    theta = qml.numpy.array([0.1, 0.2, 0.3][:size], requires_grad=True)
    with pytest.raises(NotImplementedError, match="broadcasted"):
        qml.jacobian(circuit)(theta)


@pytest.mark.parametrize("wires", [2, 4, 8, 12])
def test_structured_multiqubit_qnode_matches_default_qubit(wires):
    ours = qml.device("pauliprop.cpu", wires=wires)
    reference = qml.device("default.qubit", wires=wires)

    def circuit():
        qml.RY(0.37, wires=0)
        for wire in range(1, wires):
            qml.CNOT(wires=[wire - 1, wire])
        return qml.expval(qml.Z(wires - 1))

    assert qml.QNode(circuit, ours)() == pytest.approx(qml.QNode(circuit, reference)())


@pytest.mark.parametrize(
    "operation",
    [
        lambda: qml.GeneralizedAmplitudeDamping(0.1, 0.2, wires=0),
        lambda: qml.measurements.MidMeasureMP(wires=0),
    ],
)
def test_unsupported_noise_and_mid_circuit_measurement_are_rejected(operation):
    device = qml.device("pauliprop.cpu", wires=1)
    tape = qml.tape.QuantumScript([operation()], [qml.expval(qml.Z(0))])
    with pytest.raises(ValueError, match="Unsupported operation"):
        device.execute(tape)


@pytest.mark.parametrize("gate", [qml.CRX, qml.CRY, qml.CRZ])
def test_controlled_rotation_forward_and_gradient_match_default_qubit(gate):
    ours = qml.device("pauliprop.cpu", wires=2)
    reference = qml.device("default.qubit", wires=2)

    def function(device):
        @qml.qnode(device, diff_method="parameter-shift")
        def circuit(theta):
            qml.H(0)
            gate(theta, wires=[0, 1])
            return qml.expval(qml.Z(1))

        return circuit

    theta = qml.numpy.array(0.37, requires_grad=True)
    actual, expected = function(ours), function(reference)
    assert actual(theta) == pytest.approx(expected(theta), abs=1e-10)
    assert qml.grad(actual)(theta) == pytest.approx(qml.grad(expected)(theta), abs=1e-8)


def test_crz_phase_and_gradient_have_nonzero_analytic_reference():
    device = qml.device("pauliprop.cpu", wires=2)

    @qml.qnode(device, diff_method="parameter-shift")
    def circuit(theta):
        qml.H(0)
        qml.H(1)
        qml.CRZ(theta, wires=[0, 1])
        return qml.expval(qml.X(1))

    theta = qml.numpy.array(0.37, requires_grad=True)
    assert circuit(theta) == pytest.approx((1 + qml.numpy.cos(theta)) / 2, abs=1e-10)
    assert qml.grad(circuit)(theta) == pytest.approx(-qml.numpy.sin(theta) / 2, abs=1e-9)


def test_sx_adjoint_rotation_direction_is_observable():
    device = qml.device("pauliprop.cpu", wires=1)
    positive = qml.tape.QuantumScript([qml.adjoint(qml.SX(0))], [qml.expval(qml.Y(0))])
    negative = qml.tape.QuantumScript([qml.SX(0)], [qml.expval(qml.Y(0))])
    assert device.execute(positive) == pytest.approx(1.0)
    assert device.execute(negative) == pytest.approx(-1.0)


def test_multiwire_rotation_is_one_native_truncation_step():
    device = qml.device("pauliprop.cpu", wires=2, max_weight=0)
    tape = qml.tape.QuantumScript([qml.PauliRot(0.0, "XX", wires=[0, 1])], [qml.expval(qml.Z(0))])
    assert len(device._serialize(tape)[2]) == 1
    assert device.execute(tape) == pytest.approx(0.0)


def test_lossy_finite_diff_uses_full_stable_schedule_with_real_discard(monkeypatch):
    from pennylane_pauliprop import _core

    original = _core.execute_native
    schedules = []

    def recorded(*args):
        schedules.append(
            (
                args[0],
                tuple(args[1]),
                tuple((name, tuple(wires)) for name, wires, _ in args[2]),
                tuple(tuple(terms) for terms in args[3]),
                args[4:-1],
            )
        )
        return original(*args)

    monkeypatch.setattr(_core, "execute_native", recorded)
    device = qml.device(
        "pauliprop.cpu",
        wires=2,
        min_abs_coeff=0.1,
        allow_approximate_finite_diff=True,
    )
    hamiltonian = 0.6 * qml.Z(0) + 0.2 * qml.X(1)

    def function(method, h=None):
        kwargs = {"gradient_kwargs": {"h": h}} if h is not None else {}

        @qml.qnode(device, diff_method=method, **kwargs)
        def circuit(theta):
            qml.RY(theta, wires=0)
            qml.CRY(0.4 * theta, wires=[0, 1])
            return qml.expval(hamiltonian)

        return circuit

    forward = function(None)
    with qml.Tracker(device) as tracker:
        forward(0.7)
    assert tracker.history["pauli_stats"][0][0]["discarded_l1"] > 0
    for h in (1e-3, 1e-4, 1e-5):
        theta = qml.numpy.array(0.7, requires_grad=True)
        actual = qml.grad(function("finite-diff", h))(theta)
        central = (forward(0.7 + h) - forward(0.7 - h)) / (2 * h)
        assert actual == pytest.approx(central, abs=1e-3)
    assert len(schedules) > 6
    assert len(set(schedules)) == 1


@pytest.mark.parametrize("gate", [qml.Toffoli, qml.CSWAP])
def test_three_wire_decomposition_matches_default_qubit(gate):
    ours = qml.device("pauliprop.cpu", wires=3)
    reference = qml.device("default.qubit", wires=3)

    def circuit():
        qml.H(0)
        qml.X(1)
        gate(wires=[0, 1, 2])
        return qml.expval(qml.Z(2))

    assert qml.QNode(circuit, ours)() == pytest.approx(qml.QNode(circuit, reference)())


def test_tracker_counts_tape_executions_without_sampling():
    device = qml.device("pauliprop.cpu", wires=1)
    tape = qml.tape.QuantumScript([qml.RY(0.2, 0)], [qml.expval(qml.Z(0))])
    with qml.Tracker(device) as tracker:
        assert device.execute(tape) == pytest.approx(qml.numpy.cos(0.2))
        assert device.execute((tape, tape)) == pytest.approx((qml.numpy.cos(0.2),) * 2)
        assert device.execute(()) == ()
    assert tracker.totals["batches"] == 3
    assert tracker.totals["executions"] == 3
    assert tracker.totals["tape_executions"] == 3
    assert tracker.totals["native_propagations"] == 3
    assert tracker.totals["native_gate_count"] == 3
    assert tracker.history["executions"] == [1, 1, 1]
    assert tracker.history["batches"] == [1, 1, 1]
    assert "shots" not in tracker.totals
    assert "shots" not in tracker.history
    assert len(tracker.history["pauli_stats"]) == 3
    assert tracker.history["pauli_stats"][0][0]["generated_terms"] == 2
    assert tracker.history["pauli_stats"][0][0]["peak_terms"] == 2


def test_tracker_keeps_truncation_stats_per_measurement():
    device = qml.device("pauliprop.cpu", wires=1, max_weight=0)
    tape = qml.tape.QuantumScript(
        [qml.RY(0.2, wires=0)],
        [qml.expval(qml.Z(0)), qml.expval(qml.Identity(0))],
    )
    with qml.Tracker(device) as tracker:
        assert device.execute(tape) == pytest.approx((0.0, 1.0))
    stats = tracker.history["pauli_stats"][0]
    assert len(stats) == 2
    assert stats[0]["discarded_terms"] == 2
    assert stats[1]["discarded_terms"] == 0
    assert stats[0]["discarded_l1"] == pytest.approx(
        abs(qml.numpy.cos(0.2)) + abs(qml.numpy.sin(0.2))
    )
    assert stats[0]["discarded_l2_squared"] == pytest.approx(1.0)
    assert stats[0]["peak_terms"] == 2
    assert stats[0]["generated_terms"] == 2
    assert stats[0]["merged_terms"] == 0
    assert tracker.totals["native_propagations"] == 2
    assert tracker.totals["executions"] == 1


@pytest.mark.parametrize("wires", [2, 4, 8, 12])
def test_seeded_mixed_gate_circuits_match_default_qubit(wires):
    rng = np.random.default_rng(20261203 + wires)
    angle = rng.uniform(-1.0, 1.0, size=7)
    control = int(rng.integers(0, wires - 1))
    target = control + 1
    ours = qml.device("pauliprop.cpu", wires=wires)
    reference = qml.device("default.qubit", wires=wires)

    def circuit():
        qml.Rot(*angle[:3], wires=control)
        qml.H(wires=target)
        qml.CRX(angle[3], wires=[control, target])
        qml.CRY(angle[4], wires=[target, control])
        qml.CNOT(wires=[control, target])
        qml.RZ(angle[5], wires=target)
        qml.RY(angle[6], wires=control)
        return (
            qml.expval(qml.X(control) @ qml.Y(target)),
            qml.expval(0.6 * qml.Z(control) - 0.3 * qml.X(target)),
        )

    assert qml.QNode(circuit, ours)() == pytest.approx(
        qml.QNode(circuit, reference)(), abs=1e-10, rel=1e-9
    )


def test_four_active_wires_and_two_measurements_match_default_qubit():
    ours = qml.device("pauliprop.cpu", wires=4)
    reference = qml.device("default.qubit", wires=4)

    def function(device):
        @qml.qnode(device, diff_method="parameter-shift")
        def circuit(theta):
            for wire, angle in enumerate((0.23, -0.37, 0.41, -0.19)):
                qml.RY(angle, wires=wire)
            qml.CNOT(wires=[0, 1])
            qml.CNOT(wires=[2, 3])
            qml.PauliRot(theta, "XYZI", wires=[0, 1, 2, 3])
            qml.IsingYY(-0.3 * theta, wires=[1, 2])
            return qml.expval(qml.Z(0) @ qml.X(2)), qml.expval(qml.Y(1) @ qml.Z(3))

        return circuit

    theta = qml.numpy.array(0.27, requires_grad=True)
    actual, expected = function(ours), function(reference)
    assert np.asarray(actual(theta), dtype=float) == pytest.approx(
        np.asarray(expected(theta), dtype=float), abs=1e-10
    )
    assert np.asarray(qml.jacobian(lambda x: qml.numpy.stack(actual(x)))(theta)) == pytest.approx(
        np.asarray(qml.jacobian(lambda x: qml.numpy.stack(expected(x)))(theta)), abs=1e-8
    )


def test_empty_batch_and_zero_measurement_tape_shapes():
    device = qml.device("pauliprop.cpu", wires=1)
    assert device.execute(()) == ()
    tape = qml.tape.QuantumScript([qml.RY(0.2, wires=0)], [])
    assert device.execute(tape) == ()
    assert device.execute((tape,)) == ((),)


def test_eigenvalue_only_expectation_is_rejected_explicitly():
    device = qml.device("pauliprop.cpu", wires=1)
    measurement = qml.measurements.ExpectationMP(wires=[0], eigvals=[1.0, -1.0])
    tape = qml.tape.QuantumScript([], [measurement])
    with pytest.raises(ValueError, match="Pauli-representable observable"):
        device.execute(tape)


def test_original_tape_rejects_unsupported_operation_before_gradient_expansion():
    from pennylane.devices import ExecutionConfig

    device = qml.device("pauliprop.cpu", wires=1)
    tape = qml.tape.QuantumScript(
        [qml.QubitUnitary([[0, 1], [1, 0]], wires=0), qml.RY(0.3, wires=0)],
        [qml.expval(qml.Z(0))],
    )
    with pytest.raises(ValueError, match="Unsupported operation"):
        device.setup_execution_config(ExecutionConfig(gradient_method="finite-diff"), tape)


@pytest.mark.parametrize("gate", [qml.CRX, qml.CRY, qml.CRZ, qml.Toffoli, qml.CSWAP])
def test_adjoint_composite_gates_match_default_qubit(gate):
    wires = 3 if gate in (qml.Toffoli, qml.CSWAP) else 2
    ours = qml.device("pauliprop.cpu", wires=wires)
    reference = qml.device("default.qubit", wires=wires)

    def circuit():
        qml.RY(0.31, wires=0)
        qml.RX(-0.47, wires=1)
        if wires == 3:
            qml.RY(0.59, wires=2)
            qml.adjoint(gate(wires=range(wires)))
            return qml.expval(qml.Z(2) + 0.2 * (qml.X(0) @ qml.X(2)))
        qml.adjoint(gate(0.37, wires=range(wires)))
        return qml.expval(qml.Z(1) + 0.3 * (qml.X(0) @ qml.Y(1)))

    assert qml.QNode(circuit, ours)() == pytest.approx(qml.QNode(circuit, reference)(), abs=1e-10)
