import numpy as np
import pennylane as qml
import pytest
from pennylane.devices import ExecutionConfig
from pennylane_pauliprop import ResourceLimitError


@pytest.mark.parametrize("noisy", [False, True])
@pytest.mark.parametrize("storage", ["hash", "sorted"])
def test_pauli_sum_variance_matches_dense_reference(noisy, storage):
    def circuit():
        qml.RY(0.37, "a")
        qml.CNOT(["a", "b"])
        if noisy:
            qml.AmplitudeDamping(0.24, "b")
        obs = 0.3 * qml.X("a") + 0.7 * qml.Z("a") + 0.2 * qml.Z("b") + 0.1 * qml.I("a")
        return qml.var(obs), qml.probs(wires=["b"]), qml.expval(qml.Z("a"))

    ours = qml.device("pauliprop.cpu", storage=storage, threads=2)
    reference = qml.device("default.mixed" if noisy else "default.qubit", wires=["a", "b"])
    actual = qml.QNode(circuit, ours, diff_method=None)()
    expected = qml.QNode(circuit, reference, diff_method=None)()
    for value, oracle in zip(actual, expected, strict=True):
        np.testing.assert_allclose(value, oracle, atol=1e-10)


def test_variance_drops_identity_offset_and_tracks_only_native_moments():
    device = qml.device("pauliprop.cpu")
    tape = qml.tape.QuantumScript([qml.H(0)], [qml.var(1e200 * qml.I(0) + qml.Z(0))])
    with qml.Tracker(device) as tracker:
        assert device.execute(tape) == pytest.approx(1)
    assert tracker.totals["native_propagations"] == 1
    assert len(tracker.history["pauli_stats"][0]) == 1


def test_variance_respects_scope_and_resource_guards():
    tape = qml.tape.QuantumScript([qml.RY(0.2, 0)], [qml.var(qml.Z(0))], trainable_params=[0])
    device = qml.device("pauliprop.cpu")
    with pytest.raises(ValueError, match="forward-only"):
        device.setup_execution_config(ExecutionConfig(gradient_method="device"), tape)
    with pytest.raises(ValueError, match="lossless"):
        qml.device("pauliprop.cpu", max_weight=1).execute(tape)
    with pytest.raises(RuntimeError, match="max_workspace_bytes"):
        qml.device("pauliprop.cpu", max_workspace_bytes=0).execute(tape)
    large = tape.copy(measurements=[qml.var(qml.sum(*(qml.Z(i) for i in range(17))))])
    with pytest.raises(ValueError, match="16"):
        device.execute(large)


@pytest.mark.parametrize("storage", ["hash", "sorted"])
@pytest.mark.parametrize("scale", [1e7, 1e8, 1e9, 1e155])
@pytest.mark.parametrize("excited", [False, True])
def test_large_deterministic_component_preserves_unit_variance(storage, scale, excited):
    @qml.qnode(qml.device("pauliprop.cpu", wires=1, storage=storage), diff_method=None)
    def circuit():
        if excited:
            qml.X(0)
        return qml.var(scale * qml.Z(0) + qml.X(0))

    assert circuit() == pytest.approx(1.0, abs=1e-10)


@pytest.mark.parametrize("excited", [False, True])
def test_variance_commuting_pair_preserves_negative_product_phase(excited):
    gates = [qml.X(1)] if excited else [qml.H(0), qml.CNOT([0, 1])]
    obs = qml.X(0) @ qml.X(1) + qml.Y(0) @ qml.Y(1)
    device = qml.device("pauliprop.cpu", wires=2)
    tape = qml.tape.QuantumScript(gates, [qml.var(obs)])
    with qml.Tracker(device) as tracker:
        assert device.execute(tape) == pytest.approx(4.0 if excited else 0.0, abs=1e-12)
    assert tracker.totals["native_propagations"] == 3


def test_variance_range_and_subnormal_rounding():
    device = qml.device("pauliprop.cpu")
    smallest = np.nextafter(0.0, 1.0)

    def variance(obs):
        return device.execute(qml.tape.QuantumScript([], [qml.var(obs)]))

    assert variance(1e155 * qml.Z(0)) == 0.0
    assert variance(1e200 * qml.I(0)) == 0.0
    assert variance(0.0 * qml.Z(0)) == 0.0
    assert variance(float(np.sqrt(smallest)) * qml.X(0)) == smallest
    assert variance(float(np.sqrt(smallest) / 2) * qml.X(0)) == 0.0
    with pytest.raises(OverflowError, match="finite FP64 range"):
        variance(1e155 * qml.X(0))


@pytest.mark.parametrize("storage", ["hash", "sorted"])
def test_variance_bounds_actual_moments_and_checks_original_input(storage):
    obs = qml.Z(0) + 2 * qml.Z(1) + 3 * qml.Z(2)
    tape = qml.tape.QuantumScript([], [qml.var(obs)])
    device = qml.device("pauliprop.cpu", storage=storage, max_terms=1, max_input_contributions=3)
    with qml.Tracker(device) as tracker:
        assert device.execute(tape) == 0.0
    assert tracker.totals["native_propagations"] == 6
    offset = tape.copy(measurements=[qml.var(obs + qml.I(0))])
    with pytest.raises(ResourceLimitError, match="max_input_contributions"):
        device.execute(offset)
    active = tape.copy(operations=[qml.RY(0.4, 0)])
    with pytest.raises(RuntimeError, match="max_terms"):
        device.execute(active)
    assert device.execute(tape) == 0.0


@pytest.mark.parametrize("method", ["device", "best", "parameter-shift", "finite-diff"])
def test_qnode_refuses_variance_differentiation(method):
    @qml.qnode(qml.device("pauliprop.cpu"), diff_method=method)
    def circuit(theta):
        qml.RY(theta, 0)
        return qml.expval(qml.Z(0)), qml.var(qml.Z(0))

    with pytest.raises(
        (ValueError, qml.exceptions.QuantumFunctionError),
        match="Variance measurements are forward-only|does not support device",
    ):
        qml.grad(lambda p: circuit(p)[1])(qml.numpy.array(0.4, requires_grad=True))


def test_variance_refuses_native_derivative_entry_points():
    device = qml.device("pauliprop.cpu")
    tape = qml.tape.QuantumScript([qml.RY(0.3, 0)], [qml.var(qml.Z(0))], trainable_params=[0])
    for method in (device.compute_derivatives, device.execute_and_compute_derivatives):
        with pytest.raises(ValueError, match="forward-only"):
            method(tape)
    for method in (
        device.compute_jvp,
        device.compute_vjp,
        device.execute_and_compute_jvp,
        device.execute_and_compute_vjp,
    ):
        with pytest.raises(ValueError, match="forward-only"):
            method(tape, 1.0)


def test_transform_batch_rejects_secondary_variance_tape():
    device = qml.device("pauliprop.cpu")

    def circuit(theta):
        gates = [qml.RY(theta, 0)]
        first = qml.tape.QuantumScript(gates, [qml.expval(qml.Z(0))], trainable_params=[0])
        second = qml.tape.QuantumScript(gates, [qml.var(qml.Z(0))], trainable_params=[0])
        return qml.execute(
            (first, second), device, diff_method="finite-diff", interface="autograd"
        )[1]

    with pytest.raises(ValueError, match="Variance measurements are forward-only"):
        qml.grad(circuit)(qml.numpy.array(0.4, requires_grad=True))


def test_variance_at_term_limit_reuses_duplicate_product_moments():
    words = {
        qml.pauli.PauliWord({wire: "Z" for wire in range(4) if mask & (1 << wire)}): 1.0
        for mask in range(16)
    }
    obs = qml.pauli.PauliSentence(words).operation()
    device = qml.device("pauliprop.cpu", wires=4)
    tape = qml.tape.QuantumScript([qml.H(0)], [qml.var(obs)])
    with qml.Tracker(device) as tracker:
        assert device.execute(tape) == pytest.approx(64.0)
    assert tracker.totals["native_propagations"] == 15
