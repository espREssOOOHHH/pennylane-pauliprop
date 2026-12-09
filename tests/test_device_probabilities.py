import numpy as np
import pennylane as qml
import pytest
from pennylane.devices import ExecutionConfig


@pytest.mark.parametrize("storage", ["hash", "sorted"])
@pytest.mark.parametrize("noisy", [False, True])
def test_marginals_preserve_requested_wire_order_and_mixed_measurements(storage, noisy):
    wires = ["left", 44, "right"]
    ours = qml.device("pauliprop.cpu", wires=wires, storage=storage, threads=4)
    dense = qml.device("default.mixed" if noisy else "default.qubit", wires=wires)

    def circuit():
        qml.RY(0.73, "left")
        qml.CNOT(["left", "right"])
        qml.X(44)
        qml.RX(-0.2, "right")
        if noisy:
            qml.AmplitudeDamping(0.35, "right")
        return (
            qml.probs(wires=["right", 44]),
            qml.expval(qml.Z("left")),
            qml.probs(),
        )

    actual = qml.QNode(circuit, ours, diff_method=None)()
    expected = qml.QNode(circuit, dense, diff_method=None)()
    for result, reference in zip(actual, expected, strict=True):
        np.testing.assert_allclose(result, reference, atol=1e-10, rtol=1e-9)
    assert np.sum(actual[0]) == pytest.approx(1.0)


def test_sparse_probabilities_at_wire_limit_and_tracker_counts():
    device = qml.device("pauliprop.cpu", wires=512, threads=4)
    tape = qml.tape.QuantumScript(
        [qml.X(511)], [qml.probs(wires=[511, 0]), qml.probs(wires=[64]), qml.expval(qml.Z(0))]
    )
    with qml.Tracker(device) as tracker:
        two_wires, one_wire, expectation = device.execute(tape)
    np.testing.assert_array_equal(two_wires, [0, 0, 1, 0])
    np.testing.assert_array_equal(one_wire, [1, 0])
    assert expectation == 1.0
    assert tracker.totals["native_propagations"] == 5
    assert len(tracker.history["pauli_stats"][0]) == 5
    np.testing.assert_array_equal(tracker.history["results"][0][0], two_wires)


def test_broadcast_probability_and_dynamic_wires():
    @qml.qnode(qml.device("pauliprop.cpu"), diff_method=None)
    def circuit(theta):
        qml.RY(theta, "b")
        qml.X("a")
        return qml.probs(wires=["a", "b"])

    theta = np.array([0.0, 0.8])
    expected = np.column_stack(
        [np.zeros(2), np.zeros(2), np.cos(theta / 2) ** 2, np.sin(theta / 2) ** 2]
    )
    np.testing.assert_allclose(circuit(theta), expected, atol=1e-12)


def test_parallel_batch_preserves_dynamic_all_wire_order_and_result_shapes():
    device = qml.device("pauliprop.cpu", threads=2)
    all_wires = qml.tape.QuantumScript([qml.X("last"), qml.Identity("first")], [qml.probs()])
    expectation = qml.tape.QuantumScript([], [qml.expval(qml.Z("first"))])
    vector, scalar = device.execute((all_wires, expectation))
    np.testing.assert_array_equal(vector, [0, 0, 1, 0])
    assert scalar == 1


def test_probability_cap_is_checked_on_resolved_wires():
    device = qml.device("pauliprop.cpu", wires=9)
    allowed = qml.tape.QuantumScript([qml.X(0)], [qml.probs(wires=range(8))])
    too_wide = qml.tape.QuantumScript([], [qml.probs()])
    actual = device.execute(allowed)
    assert actual.shape == (256,)
    assert actual[128] == 1
    assert np.count_nonzero(actual) == 1
    with pytest.raises(ValueError, match="between 1 and 8"):
        device.execute(too_wide)


def test_probabilities_require_lossless_computational_basis_and_respect_budget():
    tape = qml.tape.QuantumScript([qml.H(0)], [qml.probs(wires=0)])
    rotated = tape.copy(measurements=[qml.probs(op=qml.X(0))])
    with pytest.raises(ValueError, match="computational basis"):
        qml.device("pauliprop.cpu").execute(rotated)
    with pytest.raises(ValueError, match="lossless"):
        qml.device("pauliprop.cpu", max_weight=1).execute(tape)
    with pytest.raises(RuntimeError, match="max_workspace_bytes"):
        qml.device("pauliprop.cpu", max_workspace_bytes=0).execute(tape)
    with pytest.raises(ValueError, match="Finite shots"):
        qml.device("pauliprop.cpu").execute(tape.copy(shots=100))


@pytest.mark.parametrize("method", ["device", "parameter-shift", "finite-diff"])
def test_probability_measurement_is_forward_only(method):
    device = qml.device("pauliprop.cpu")
    tape = qml.tape.QuantumScript([qml.RY(0.2, 0)], [qml.probs(wires=0)], trainable_params=[0])
    config = ExecutionConfig(gradient_method=method)
    assert not device.supports_derivatives(config, tape)
    with pytest.raises(ValueError, match="forward-only"):
        device.setup_execution_config(config, tape)
