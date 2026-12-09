import numpy as np
import pennylane as qml
import pytest
from pennylane.devices import ExecutionConfig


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


def test_variance_drops_identity_offset_before_squaring_and_tracks_two_moments():
    device = qml.device("pauliprop.cpu")
    tape = qml.tape.QuantumScript([qml.H(0)], [qml.var(1e200 * qml.I(0) + qml.Z(0))])
    with qml.Tracker(device) as tracker:
        assert device.execute(tape) == pytest.approx(1)
    assert tracker.totals["native_propagations"] == 2
    assert len(tracker.history["pauli_stats"][0]) == 2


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
