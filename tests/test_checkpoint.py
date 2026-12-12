import numpy as np
import pennylane as qml
import pytest


@pytest.mark.parametrize("interval", [0, -1, True, 1.5, 1 << 100])
def test_checkpoint_interval_requires_positive_native_integer(interval):
    with pytest.raises(ValueError, match="checkpoint_interval"):
        qml.device("pauliprop.cpu", wires=2, checkpoint_interval=interval)


def test_checkpoint_rejects_rewind():
    with pytest.raises(ValueError, match="checkpoint_interval"):
        qml.device(
            "pauliprop.cpu", wires=1, checkpoint_interval=2, gradient_semantics="approximate_rewind"
        )


def mixed_tape():
    return qml.tape.QuantumScript(
        [qml.RY(0.41, 0), qml.CNOT([0, 1]), qml.RX(-0.29, 1)],
        [qml.expval(qml.Z(0)), qml.probs(wires=[1, 0])],
        trainable_params=[0, 1],
    )


def assert_same_tree(actual, expected):
    actual_leaves, actual_structure = qml.pytrees.flatten(actual)
    expected_leaves, expected_structure = qml.pytrees.flatten(expected)
    assert actual_structure == expected_structure
    for lhs, rhs in zip(actual_leaves, expected_leaves, strict=True):
        np.testing.assert_array_equal(lhs, rhs)


@pytest.mark.parametrize("threads", [1, 2, 4, 8])
def test_checkpoint_native_products_preserve_order_and_tracker(threads):
    tape = mixed_tape()
    empty = qml.tape.QuantumScript([], [qml.expval(qml.Z(1))], trainable_params=[])
    full = qml.device("pauliprop.cpu", wires=2, threads=threads)
    replay = qml.device("pauliprop.cpu", wires=2, threads=threads, checkpoint_interval=2)
    cotangents = (0.25, np.array([0.0, -0.5, 0.25, 0.75]))
    for method, args in (
        ("compute_derivatives", ((tape, empty),)),
        ("execute_and_compute_derivatives", ((tape, empty),)),
        ("compute_jvp", (tape, (0.3, -0.7))),
        ("execute_and_compute_jvp", (tape, (0.3, -0.7))),
        ("compute_vjp", (tape, cotangents)),
        ("execute_and_compute_vjp", (tape, cotangents)),
    ):
        expected = getattr(full, method)(*args)
        assert_same_tree(getattr(replay, method)(*args), expected)
    with qml.Tracker(full) as full_tracker, qml.Tracker(replay) as replay_tracker:
        full.execute_and_compute_vjp(tape, cotangents)
        replay.execute_and_compute_vjp(tape, cotangents)
        replay.execute_and_compute_jvp(tape, (0.3, -0.7))
    assert replay_tracker.history["pauli_stats"][0] == full_tracker.history["pauli_stats"][0]
    assert replay_tracker.history["recomputed_steps"] == [12, 0]


def test_checkpoint_qnode_shared_parameter_matches_dense_oracle():
    replay = qml.device("pauliprop.cpu", wires=2, checkpoint_interval=1)
    dense = qml.device("default.qubit", wires=2)

    def circuit(theta):
        qml.RY(theta, 0)
        qml.CNOT([0, 1])
        qml.RX(theta, 1)
        return qml.expval(qml.Z(1))

    actual = qml.QNode(circuit, replay, diff_method="device")
    oracle = qml.QNode(circuit, dense, diff_method="backprop")
    angle = qml.numpy.array(0.41, requires_grad=True)
    np.testing.assert_allclose(actual(angle), oracle(angle), atol=1e-14)
    np.testing.assert_allclose(qml.grad(actual)(angle), qml.grad(oracle)(angle), atol=1e-14)


def test_checkpoint_workspace_budget_and_retry():
    tape = mixed_tape()
    device = qml.device("pauliprop.cpu", wires=2, checkpoint_interval=1, threads=4)
    with qml.Tracker(device) as tracker:
        expected = device.compute_derivatives(tape)
    (peak,) = tracker.history["peak_workspace_bytes"]
    # A serial probe makes the exact PMR boundary deterministic.
    device.threads = 1
    with qml.Tracker(device) as tracker:
        device.compute_derivatives(tape)
    (serial_peak,) = tracker.history["peak_workspace_bytes"]
    assert peak >= serial_peak > 0
    device.max_workspace_bytes = serial_peak - 1
    with pytest.raises(RuntimeError, match="max_workspace_bytes"):
        device.compute_derivatives(tape)
    device.max_workspace_bytes = serial_peak
    assert_same_tree(device.compute_derivatives(tape), expected)
    device.threads = 4
    device.max_workspace_bytes = 1
    with pytest.raises(RuntimeError, match="max_workspace_bytes"):
        device.compute_derivatives(tape)
    device.max_workspace_bytes = 4 * peak
    assert_same_tree(device.compute_derivatives(tape), expected)


def test_checkpoint_local_independent_measurements_and_vjp():
    tape = qml.tape.QuantumScript(
        [qml.RY(0.3, 0), qml.AmplitudeDamping(0.25, 0), qml.RY(0.0, 0)],
        [qml.expval(qml.Z(0)), qml.expval(qml.X(0)), qml.expval(qml.Z(0) @ qml.Z(1))],
        trainable_params=[0, 2],
    )
    options = dict(
        wires=2,
        threads=4,
        gradient_semantics="local_truncated",
        min_abs_coeff=0.75 * np.sin(0.3),
        max_weight=1,
    )
    full = qml.device("pauliprop.cpu", **options)
    replay = qml.device("pauliprop.cpu", **options, checkpoint_interval=2)
    with qml.Tracker(full) as ft, qml.Tracker(replay) as rt:
        expected = full.execute_and_compute_derivatives(tape)
        assert_same_tree(replay.execute_and_compute_derivatives(tape), expected)
    assert rt.history["pauli_stats"] == ft.history["pauli_stats"]
    assert rt.history["near_truncation_boundary"] == ft.history["near_truncation_boundary"]
    cotangents = (0.25, -0.75, 0.5)
    assert_same_tree(replay.compute_vjp(tape, cotangents), full.compute_vjp(tape, cotangents))


@pytest.mark.parametrize("interface", ["jax", "torch"])
def test_checkpoint_framework_gradient(interface):
    framework = pytest.importorskip(interface)
    device = qml.device("pauliprop.cpu", wires=1, checkpoint_interval=1)

    @qml.qnode(device, interface=interface, diff_method="device")
    def circuit(theta):
        qml.RY(theta, 0)
        qml.PhaseDamping(0.75, 0)
        return qml.expval(qml.X(0))

    if interface == "jax":
        with framework.experimental.enable_x64():
            result = framework.grad(circuit)(framework.numpy.asarray(0.3))
    else:
        default_dtype = framework.get_default_dtype()
        try:
            framework.set_default_dtype(framework.float64)
            theta = framework.tensor(0.3, requires_grad=True, dtype=framework.float64)
            circuit(theta).backward()
            result = theta.grad
        finally:
            framework.set_default_dtype(default_dtype)
    np.testing.assert_allclose(float(result), 0.5 * np.cos(0.3), atol=1e-12, rtol=0.0)


@pytest.mark.parametrize("interval", [1, 2, 3, 99])
def test_local_checkpoint_multisegment_fixed_mask_oracle(interval):
    a, b = 0.35, 0.2
    tape = qml.tape.QuantumScript(
        [qml.RY(a, 0), qml.AmplitudeDamping(0.25, 0), qml.RY(b, 0)],
        [qml.expval(qml.Z(0))],
        trainable_params=[0, 2],
    )
    device = qml.device(
        "pauliprop.cpu",
        wires=1,
        checkpoint_interval=interval,
        min_abs_coeff=0.3,
        gradient_semantics="local_truncated",
    )
    with qml.Tracker(device) as tracker:
        value, gradient = device.execute_and_compute_derivatives(tape)
    np.testing.assert_allclose(value, 0.75 * np.cos(a) * np.cos(b), atol=1e-14)
    np.testing.assert_allclose(
        gradient, -0.75 * np.array([np.sin(a) * np.cos(b), np.cos(a) * np.sin(b)]), atol=1e-14
    )
    assert tracker.history["pauli_stats"][0][0]["discarded_terms"] == 3
    assert tracker.history["recomputed_steps"] == [3]


@pytest.mark.parametrize("wires", [1, 64, 65, 128, 129, 256, 257, 512])
def test_checkpoint_native_widths_and_noop(wires):
    target = wires - 1
    tape = qml.tape.QuantumScript(
        [qml.RY(0.3, target), qml.Identity(target), qml.RY(-0.2, target)],
        [qml.expval(qml.Z(target)), qml.probs(wires=[target])],
        trainable_params=[0, 1],
    )
    noop = qml.tape.QuantumScript(
        [qml.Identity(target), qml.GlobalPhase(0.4)],
        [qml.expval(qml.Z(target))],
        trainable_params=[0],
    )
    expected = qml.device("pauliprop.cpu", wires=wires)
    for interval in (1, 2, 3):
        device = qml.device("pauliprop.cpu", wires=wires, checkpoint_interval=interval)
        with qml.Tracker(device) as tracker:
            result = device.execute_and_compute_derivatives((tape, noop))
        assert_same_tree(result, expected.execute_and_compute_derivatives((tape, noop)))
        assert tracker.history["recomputed_steps"] == [4, 0]
        np.testing.assert_allclose(result[0][0][0], np.cos(0.1), atol=1e-14)


def test_checkpoint_cross_limb_mixed_qnode_matches_dense_oracle():
    replay = qml.device("pauliprop.cpu", wires=65, checkpoint_interval=2)
    dense = qml.device("default.mixed", wires=[0, 64])

    def circuit(theta):
        qml.RY(theta[0], 0)
        qml.CNOT([0, 64])
        qml.PhaseDamping(0.25, 64)
        qml.Rot(theta[0], theta[1], -theta[0], wires=64)
        return qml.expval(qml.Z(0)), qml.probs(wires=[64, 0])

    def packed(device, method):
        node = qml.QNode(circuit, device, diff_method=method)

        def evaluate(theta):
            value, probability = node(theta)
            return qml.math.concatenate((qml.math.reshape(value, (1,)), probability))

        return evaluate

    theta = qml.numpy.array([0.3, -0.5], requires_grad=True)
    actual = packed(replay, "device")
    oracle = packed(dense, "backprop")
    np.testing.assert_allclose(actual(theta), oracle(theta), atol=1e-12)
    np.testing.assert_allclose(qml.jacobian(actual)(theta), qml.jacobian(oracle)(theta), atol=1e-12)


@pytest.mark.parametrize("noise", [qml.BitFlip, qml.PhaseDamping])
@pytest.mark.parametrize("before", [False, True])
def test_checkpoint_replays_strict_zero_local_channel(noise, before):
    wire = 0
    rotation = qml.RY(0.0, wire)
    # Both channels map Z or X to exactly zero at their respective endpoints.
    bit_flip = noise is qml.BitFlip
    channel = noise(0.5 if bit_flip else 1.0, wire)
    initial = [qml.H(wire)] if bit_flip else []
    operations = [rotation, channel] if before else [channel, rotation]
    tape = qml.tape.QuantumScript(
        [*initial, *operations],
        [qml.expval(qml.Z(wire) if bit_flip else qml.X(wire))],
        trainable_params=[0 if before else 1],
    )
    device = qml.device(
        "pauliprop.cpu",
        wires=1,
        checkpoint_interval=1,
        gradient_semantics="local_truncated",
        max_weight=1,
    )
    theta_derivative = -1.0 if bit_flip else 1.0
    np.testing.assert_allclose(
        device.compute_derivatives(tape), 0.0 if before else theta_derivative, atol=1e-14
    )


def test_checkpoint_fixed_rotation_broadcast():
    full = qml.device("pauliprop.cpu", wires=1)
    replay = qml.device("pauliprop.cpu", wires=1, checkpoint_interval=2)

    def circuit(theta):
        qml.RY(theta, 0)
        qml.PhaseDamping(0.75, 0)
        qml.RY(np.array([0.0, 0.2, -0.5]), 0)
        return qml.expval(qml.Z(0))

    theta = qml.numpy.array(0.3, requires_grad=True)
    actual = qml.QNode(circuit, replay, diff_method="device")
    base = qml.QNode(circuit, full, diff_method="device")
    assert_same_tree(actual(theta), base(theta))
    assert_same_tree(qml.jacobian(actual)(theta), qml.jacobian(base)(theta))
