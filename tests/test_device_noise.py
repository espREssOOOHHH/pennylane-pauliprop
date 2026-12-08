import numpy as np
import pennylane as qml
import pytest
from pennylane import numpy as pnp
from pennylane.devices import ExecutionConfig


@pytest.mark.parametrize("storage", ["hash", "sorted"])
@pytest.mark.parametrize(
    ("channel", "probability"),
    [
        (qml.AmplitudeDamping, 0.0),
        (qml.AmplitudeDamping, 0.23),
        (qml.AmplitudeDamping, 0.75),
        (qml.DepolarizingChannel, 0.0),
        (qml.DepolarizingChannel, 0.23),
        (qml.DepolarizingChannel, 0.75),
        (qml.DepolarizingChannel, 1.0),
    ],
)
def test_noise_matches_dense_mixed_state(storage, channel, probability):
    def circuit():
        qml.RY(0.91, "b")
        qml.CNOT(["b", "a"])
        qml.RX(0.41, "a")
        channel(probability, "a")
        return (
            qml.expval(qml.I("a")),
            qml.expval(qml.X("a") @ qml.X("b")),
            qml.expval(qml.Y("a") @ qml.Z("b")),
            qml.expval(qml.Z("a")),
            qml.expval(qml.Z("a") @ qml.Z("b")),
        )

    ours = qml.device("pauliprop.cpu", wires=["a", "b"], storage=storage)
    dense = qml.device("default.mixed", wires=["b", "a"])
    assert qml.QNode(circuit, ours, diff_method=None)() == pytest.approx(
        qml.QNode(circuit, dense, diff_method=None)(), abs=1e-10
    )


@pytest.mark.parametrize("method", ["device", "parameter-shift", "finite-diff"])
def test_noisy_qnode_differentiates_only_rotation_parameters(method):
    def circuit(params):
        qml.RY(params[0], 0)
        qml.AmplitudeDamping(0.32, 0)
        qml.DepolarizingChannel(0.27, 0)
        qml.RX(params[1], 0)
        return qml.expval(qml.Z(0) + 0.4 * qml.Y(0) + 0.2 * qml.X(0))

    params = pnp.array([0.71, -0.28], requires_grad=True)
    dense = qml.QNode(circuit, qml.device("default.mixed", wires=1), diff_method="backprop")
    ours = qml.QNode(circuit, qml.device("pauliprop.cpu", wires=1), diff_method=method)
    tolerance = 1e-7 if method == "finite-diff" else 1e-10
    assert ours(params) == pytest.approx(dense(params), abs=1e-10)
    assert qml.grad(ours)(params) == pytest.approx(qml.grad(dense)(params), abs=tolerance)


def test_noise_has_native_jvp_and_vjp():
    tape = qml.tape.QuantumScript(
        [qml.RY(0.4, 0), qml.AmplitudeDamping(0.2, 0), qml.RY(0.0, 0)],
        [qml.expval(qml.Z(0)), qml.expval(qml.X(0))],
        trainable_params=[0, 2],
    )
    device = qml.device("pauliprop.cpu", wires=1)
    direction = np.array([0.2, 0.3])
    cotangent = np.array([0.4, -0.7])
    jacobian = np.asarray(device.compute_derivatives(tape))
    jvp = device.compute_jvp(tape, direction)
    vjp = device.compute_vjp(tape, cotangent)
    assert jvp == pytest.approx(jacobian @ direction, abs=1e-10)
    assert vjp == pytest.approx(cotangent @ jacobian, abs=1e-10)


@pytest.mark.parametrize("storage", ["hash", "sorted"])
def test_full_damping_resets_only_target_across_word_boundary(storage):
    device = qml.device("pauliprop.cpu", wires=65, storage=storage, max_terms=1)
    tape = qml.tape.QuantumScript(
        [qml.X(0), qml.X(64), qml.AmplitudeDamping(1.0, 64)],
        [
            qml.expval(qml.X(64)),
            qml.expval(qml.Y(64)),
            qml.expval(qml.Z(64)),
            qml.expval(qml.Z(0) @ qml.Z(64)),
        ],
    )
    # Full damping is exact. PennyLane 0.45.1's Kraus implementation adds epsilon
    # inside sqrt(1 - p), so use the reset state's analytic values at this endpoint.
    assert device.execute(tape) == (0.0, 0.0, 1.0, -1.0)


@pytest.mark.parametrize("storage", ["hash", "sorted"])
def test_nonunital_branch_counts_before_merge_and_obeys_weight_mask(storage):
    tape = qml.tape.QuantumScript(
        [qml.RY(0.4, "target"), qml.AmplitudeDamping(0.25, "target")],
        [qml.expval(qml.Z("target") + qml.I("target"))],
        trainable_params=[0],
    )
    device = qml.device("pauliprop.cpu", storage=storage, max_terms=2)
    with pytest.raises(RuntimeError, match="max_terms"):
        device.execute(tape)

    local = qml.device(
        "pauliprop.cpu", storage=storage, max_weight=0, gradient_semantics="local_truncated"
    )
    with qml.Tracker(local) as tracker:
        value, derivative = local.execute_and_compute_derivatives(tape)
    assert value == 1.25
    assert derivative == 0.0
    assert local.compute_jvp(tape, 1.0) == 0.0
    assert tracker.history["pauli_stats"][0][0]["discarded_terms"] == 1


@pytest.mark.parametrize("storage", ["hash", "sorted"])
def test_zero_probability_still_applies_truncation(storage):
    device = qml.device("pauliprop.cpu", storage=storage, min_abs_coeff=0.3)
    baseline = qml.tape.QuantumScript([], [qml.expval(0.2 * qml.Z(0))])
    noisy = baseline.copy(operations=[qml.DepolarizingChannel(0.0, 0)])
    assert device.execute(baseline) == 0.2
    assert device.execute(noisy) == 0.0


@pytest.mark.parametrize("storage", ["hash", "sorted"])
def test_noisy_local_gradient_matches_finite_difference_with_active_pruning(storage):
    device = qml.device(
        "pauliprop.cpu", storage=storage, min_abs_coeff=0.3, gradient_semantics="local_truncated"
    )

    def make_tape(angles):
        return qml.tape.QuantumScript(
            [qml.RY(angles[0], 0), qml.AmplitudeDamping(0.25, 0), qml.RY(angles[1], 0)],
            [qml.expval(qml.Z(0))],
            trainable_params=[0, 2],
        )

    angles = np.array([0.35, 0.2])
    direction = np.array([0.6, -0.2])
    tape = make_tape(angles)
    with qml.Tracker(device) as tracker:
        value, jacobian = device.execute_and_compute_derivatives(tape)
    assert value == pytest.approx(0.75 * np.prod(np.cos(angles)), abs=1e-12)
    assert tracker.history["pauli_stats"][0][0]["discarded_terms"] == 3

    step = 1e-5
    numerical = np.array(
        [
            (
                device.execute(make_tape(angles + step * offset))
                - device.execute(make_tape(angles - step * offset))
            )
            / (2 * step)
            for offset in np.eye(2)
        ]
    )
    assert np.all(np.abs(numerical) > 0.1)
    assert jacobian == pytest.approx(numerical, abs=1e-9)
    assert device.compute_jvp(tape, direction) == pytest.approx(numerical @ direction, abs=1e-9)
    assert device.compute_vjp(tape, -0.4) == pytest.approx(-0.4 * numerical, abs=1e-9)


def test_workspace_budget_covers_noisy_gradient():
    device = qml.device("pauliprop.cpu")
    tape = qml.tape.QuantumScript(
        [qml.RY(0.4, 0), qml.AmplitudeDamping(0.25, 0)],
        [qml.expval(qml.Z(0))],
        trainable_params=[0],
    )
    with qml.Tracker(device) as tracker:
        expected = device.execute_and_compute_derivatives(tape)
    peak = tracker.history["peak_workspace_bytes"][0]
    enough = qml.device("pauliprop.cpu", max_workspace_bytes=peak)
    capped = qml.device("pauliprop.cpu", max_workspace_bytes=peak - 1)
    assert enough.execute_and_compute_derivatives(tape) == expected
    with pytest.raises(RuntimeError, match="max_workspace_bytes"):
        capped.execute_and_compute_derivatives(tape)


@pytest.mark.parametrize("probability", [-0.01, 1.01, float("nan"), float("inf")])
def test_invalid_probabilities_are_rejected(probability):
    tape = qml.tape.QuantumScript([qml.AmplitudeDamping(probability, 0)], [qml.expval(qml.Z(0))])
    with pytest.raises(ValueError, match=r"probability.*\[0, 1\]"):
        qml.device("pauliprop.cpu").execute(tape)


def test_trainable_noise_and_rewind_are_rejected():
    device = qml.device("pauliprop.cpu")
    tape = qml.tape.QuantumScript(
        [qml.AmplitudeDamping(0.3, 0)], [qml.expval(qml.Z(0))], trainable_params=[0]
    )
    config = ExecutionConfig(gradient_method="device")
    assert not device.supports_derivatives(config, tape)
    with pytest.raises(ValueError, match="Trainable noise probability"):
        device.setup_execution_config(config, tape)
    with pytest.raises(ValueError, match="Trainable noise probability"):
        device.compute_derivatives(tape)

    fixed = tape.copy(trainable_params=[])
    rewind = qml.device("pauliprop.cpu", gradient_semantics="approximate_rewind")
    assert rewind.execute(fixed) == pytest.approx(1.0)
    assert not rewind.supports_derivatives(config, fixed)
    with pytest.raises(ValueError, match="Rewind does not support noise"):
        rewind.compute_derivatives(fixed)


@pytest.mark.parametrize("method", ["device", "parameter-shift", "finite-diff"])
def test_qnode_rejects_trainable_noise_before_gradient_transform(method):
    @qml.qnode(qml.device("pauliprop.cpu"), diff_method=method)
    def circuit(probability):
        qml.AmplitudeDamping(probability, 0)
        return qml.expval(qml.Z(0))

    # Explicit native differentiation is rejected by PennyLane's capability check.
    error, message = (
        (qml.exceptions.QuantumFunctionError, "does not support device")
        if method == "device"
        else (ValueError, "Trainable noise probability")
    )
    with pytest.raises(error, match=message):
        qml.grad(circuit)(pnp.array(0.2, requires_grad=True))
