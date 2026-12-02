"""Public M3 device execution contract."""

import pennylane as qml
import pytest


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
    tape = qml.tape.QuantumScript([qml.RX(0.1, wires=0)], [qml.probs(wires=0)])
    with pytest.raises(ValueError):
        device.execute((tape,))


@pytest.mark.parametrize("method", ["best", "parameter-shift", "finite-diff"])
def test_exact_gradients_use_pennylane_transforms(method):
    device = qml.device("pauliprop.cpu", wires=1)

    @qml.qnode(device, diff_method=method)
    def circuit(theta):
        qml.RY(theta, wires=0)
        return qml.expval(qml.Z(0))

    theta = qml.numpy.array(0.2, requires_grad=True)
    assert qml.grad(circuit)(theta) == pytest.approx(-qml.math.sin(0.2), abs=1e-6)
    assert device.supports_derivatives() is False
    assert device.supports_jvp() is False
    assert device.supports_vjp() is False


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
