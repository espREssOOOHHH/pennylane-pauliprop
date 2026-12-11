import numpy as np
import pennylane as qml
import pytest
from pennylane import numpy as pnp
from pennylane.devices import ExecutionConfig
from pennylane_pauliprop import _core

_PAULI_FLIP_CHANNELS = (qml.BitFlip, qml.PhaseFlip)
_M9_NOISE_CHANNELS = (*_PAULI_FLIP_CHANNELS, qml.PhaseDamping)
_FIXED_NOISE_CHANNELS = (qml.AmplitudeDamping, qml.DepolarizingChannel, *_M9_NOISE_CHANNELS)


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
        *((channel, p) for channel in _PAULI_FLIP_CHANNELS for p in (0.0, 0.25, 0.5, 1.0)),
        *((qml.PhaseDamping, p) for p in (0.0, 0.25, 0.5, 0.75)),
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
@pytest.mark.parametrize("width", [64, 65, 128, 129, 256, 257, 512])
def test_full_damping_removes_coherence_without_resetting_spectator(storage, width):
    device = qml.device("pauliprop.cpu", wires=[-3, *range(width - 2), "target"], storage=storage)
    tape = qml.tape.QuantumScript(
        [qml.H("target"), qml.X(-3), qml.AmplitudeDamping(1.0, "target")],
        [
            qml.expval(qml.X("target")),
            qml.expval(qml.Z("target")),
            qml.expval(qml.Z(-3) @ qml.Z("target")),
        ],
    )
    # Full damping is exact. PennyLane 0.45.1's Kraus implementation adds epsilon
    # inside sqrt(1 - p), so use the reset state's analytic values at this endpoint.
    assert device.execute(tape.copy(operations=tape.operations[:-1]))[0] == 1.0
    assert device.execute(tape) == (0.0, 1.0, -1.0)


def test_full_damping_breaks_entanglement_across_limbs():
    tape = qml.tape.QuantumScript(
        [qml.H(0), qml.CNOT([0, 64]), qml.AmplitudeDamping(1.0, 64)],
        [
            qml.expval(qml.X(0) @ qml.X(64)),
            qml.expval(qml.Y(0) @ qml.Y(64)),
            qml.expval(qml.Z(0) @ qml.Z(64)),
            qml.expval(qml.Z(64)),
            qml.expval(qml.Z(0)),
        ],
    )
    assert qml.device("pauliprop.cpu", wires=65, max_terms=1).execute(tape) == (0, 0, 0, 1, 0)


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
@pytest.mark.parametrize("channel", _FIXED_NOISE_CHANNELS)
def test_zero_probability_still_applies_truncation(storage, channel):
    device = qml.device("pauliprop.cpu", storage=storage, min_abs_coeff=0.3)
    baseline = qml.tape.QuantumScript([], [qml.expval(0.2 * qml.Z(0))])
    noisy = baseline.copy(operations=[channel(0.0, 0)])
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

    def fixed_mask_value(angles):
        before, after = angles
        # Retain Z at all three steps. Drop X, I, then X in reverse gate order.
        kept = np.cos(after) * np.array([1.0, 0.75, 0.75 * np.cos(before)])
        dropped = np.array(
            [np.sin(after), 0.25 * np.cos(after), 0.75 * np.cos(after) * np.sin(before)]
        )
        assert np.all(kept > 0.3)
        assert np.all(dropped < 0.3)
        with qml.Tracker(device) as tracker:
            actual = device.execute(make_tape(angles))
        stats = tracker.history["pauli_stats"][0][0]
        assert stats["discarded_terms"] == 3
        assert stats["discarded_l1"] == pytest.approx(dropped.sum(), abs=1e-12)
        assert stats["discarded_l2_squared"] == pytest.approx(dropped @ dropped, abs=1e-12)
        assert actual == pytest.approx(kept[-1], abs=1e-12)
        return actual

    fixed_mask_value(angles)
    exact = -0.75 * np.sin(angles) * np.cos(angles[::-1])
    for step, tolerance in [(1e-3, 5e-8), (1e-4, 1e-9), (1e-5, 1e-9), (1e-6, 1e-9), (1e-7, 2e-9)]:
        numerical = np.array(
            [
                (
                    fixed_mask_value(angles + step * offset)
                    - fixed_mask_value(angles - step * offset)
                )
                / (2 * step)
                for offset in np.eye(2)
            ]
        )
        assert numerical == pytest.approx(exact, abs=tolerance)
    assert jacobian == pytest.approx(exact, abs=1e-9)
    assert device.compute_jvp(tape, direction) == pytest.approx(exact @ direction, abs=1e-9)
    assert device.compute_vjp(tape, -0.4) == pytest.approx(-0.4 * exact, abs=1e-9)


@pytest.mark.parametrize(
    ("method", "args", "storage"),
    [
        ("execute", (), "hash"),
        ("execute", (), "sorted"),
        ("execute_and_compute_derivatives", (), "hash"),
        ("execute_and_compute_jvp", (0.4,), "hash"),
        ("execute_and_compute_vjp", (-0.7,), "hash"),
    ],
)
def test_workspace_budget_covers_noisy_paths(method, args, storage):
    device = qml.device("pauliprop.cpu", storage=storage)
    tape = qml.tape.QuantumScript(
        [qml.RY(0.4, 0), qml.AmplitudeDamping(0.25, 0)],
        [qml.expval(qml.Z(0))],
        trainable_params=[0],
    )
    with qml.Tracker(device) as tracker:
        expected = getattr(device, method)(tape, *args)
    peak = tracker.history["peak_workspace_bytes"][0]
    enough = qml.device("pauliprop.cpu", storage=storage, max_workspace_bytes=peak)
    capped = qml.device("pauliprop.cpu", storage=storage, max_workspace_bytes=peak - 1)
    assert getattr(enough, method)(tape, *args) == expected
    with pytest.raises(RuntimeError, match="max_workspace_bytes"):
        getattr(capped, method)(tape, *args)


@pytest.mark.parametrize("channel", _FIXED_NOISE_CHANNELS)
@pytest.mark.parametrize(
    ("probability", "message"),
    [
        *[(p, r"\[0, 1\]") for p in (-0.01, 1.01, float("nan"), float("inf"), -float("inf"))],
        (np.complex128(0.2 + 0j), "real scalar"),
        (True, "real scalar"),
        (np.array([0.2, 0.3]), "real scalar"),
    ],
)
def test_invalid_probabilities_are_rejected(channel, probability, message):
    tape = qml.tape.QuantumScript([channel(probability, 0)], [qml.expval(qml.Z(0))])
    with pytest.raises(ValueError, match=f"Noise probability.*{message}"):
        qml.device("pauliprop.cpu").execute(tape)


@pytest.mark.parametrize("channel", _FIXED_NOISE_CHANNELS)
@pytest.mark.parametrize("method", [None, "device", "parameter-shift", "finite-diff"])
def test_qnode_rejects_probability_arrays_but_keeps_rotation_broadcast(channel, method):
    @qml.qnode(qml.device("pauliprop.cpu", wires=1), diff_method=method)
    def circuit(angle, probability):
        qml.RY(angle, 0)
        channel(probability, 0)
        return qml.expval(qml.Z(0))

    with pytest.raises(ValueError, match="Noise probability must be a real scalar"):
        circuit(0.4, np.array([0.2, 0.3]))

    angles = np.array([0.2, 0.7])
    dense = qml.QNode(circuit.func, qml.device("default.mixed", wires=1), diff_method=None)
    expected = [dense(angle, 0.25) for angle in angles]
    assert circuit(angles, 0.25) == pytest.approx(expected, abs=1e-10)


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


@pytest.mark.parametrize("method", ["device", "best", "parameter-shift", "finite-diff"])
@pytest.mark.parametrize(("threads", "noise_first"), [(1, False), (2, False), (2, True)])
@pytest.mark.parametrize("channel", _FIXED_NOISE_CHANNELS)
def test_differentiated_batch_rejects_trainable_noise(method, threads, noise_first, channel):
    device = qml.device("pauliprop.cpu", threads=threads)

    def batch(value):
        measurement = qml.expval(qml.Z(0))
        fixed = qml.tape.QuantumScript(
            [qml.RY(value, 0), channel(0.2, 0)], [measurement], trainable_params=[0]
        )
        trainable = qml.tape.QuantumScript(
            [qml.X(0), channel(value, 0)], [measurement], trainable_params=[0]
        )
        tapes = (trainable, fixed) if noise_first else (fixed, trainable)
        results = qml.execute(tapes, device, diff_method=method, interface="autograd")
        return results[0 if noise_first else 1]

    with pytest.raises(
        (ValueError, qml.exceptions.QuantumFunctionError),
        match="Trainable noise probability|does not support device",
    ):
        qml.grad(batch)(pnp.array(0.3, requires_grad=True))


@pytest.mark.parametrize("method", ["device", "best", "parameter-shift", "finite-diff"])
def test_differentiated_batch_accepts_fixed_noise(method):
    device = qml.device("pauliprop.cpu", threads=2)

    def batch(angle):
        tapes = tuple(
            qml.tape.QuantumScript(
                [qml.RY(angle, 0), qml.AmplitudeDamping(probability, 0)],
                [qml.expval(qml.Z(0))],
                trainable_params=[0],
            )
            for probability in (0.25, 0.5)
        )
        return pnp.stack(qml.execute(tapes, device, diff_method=method, interface="autograd"))

    theta = pnp.array(0.4, requires_grad=True)
    assert qml.jacobian(batch)(theta) == pytest.approx(
        -np.sin(0.4) * np.array([0.75, 0.5]), abs=1e-7
    )


def test_batch_validates_explicit_noise_slot_before_autograd_replaces_metadata():
    device = qml.device("pauliprop.cpu")
    fixed = qml.tape.QuantumScript([qml.RY(0.2, 0)], [qml.expval(qml.Z(0))], trainable_params=[])
    noise = fixed.copy(operations=[qml.AmplitudeDamping(0.3, 0)], trainable_params=[0])
    config = ExecutionConfig(gradient_method="finite-diff")
    assert device.execute((fixed, noise), config) == pytest.approx((np.cos(0.2), 1.0))
    with pytest.raises(ValueError, match="Trainable noise probability"):
        qml.execute((fixed, noise), device, diff_method="finite-diff", interface="autograd")


def assert_scalar_noisy_products(device, tape, value, derivative):
    assert device.execute(tape) == pytest.approx(value, abs=1e-12)
    result, jacobian = device.execute_and_compute_derivatives(tape)
    assert result == pytest.approx(value, abs=1e-12)
    assert jacobian == pytest.approx(derivative, abs=1e-10)
    assert device.compute_derivatives(tape) == pytest.approx(derivative, abs=1e-10)
    assert device.compute_jvp(tape, 0.4) == pytest.approx(0.4 * derivative, abs=1e-10)
    assert device.compute_vjp(tape, -0.7) == pytest.approx(-0.7 * derivative, abs=1e-10)
    assert device.execute_and_compute_jvp(tape, 0.4) == pytest.approx(
        (value, 0.4 * derivative), abs=1e-10
    )
    assert device.execute_and_compute_vjp(tape, -0.7) == pytest.approx(
        (value, -0.7 * derivative), abs=1e-10
    )


def test_structural_zero_crosses_full_damping():
    tape = qml.tape.QuantumScript(
        [qml.X(0), qml.AmplitudeDamping(1.0, 0), qml.RX(0.0, 0)],
        [qml.expval(qml.Y(0))],
        trainable_params=[1],
    )
    assert_scalar_noisy_products(qml.device("pauliprop.cpu"), tape, 0.0, -1.0)


def test_nonunital_identity_cancellation_keeps_adjoint_support():
    # The fixed I contribution cancels the channel's Z-to-I contribution at theta.
    # Derive the fixed coefficient from a native sin(theta) measurement to keep
    # cancellation exact across libm implementations.
    device = qml.device("pauliprop.cpu")
    theta = 0.4
    rotation = qml.RY(theta, 0)
    sine = device.execute(qml.tape.QuantumScript([rotation], [qml.expval(qml.X(0))]))
    tape = qml.tape.QuantumScript(
        [qml.AmplitudeDamping(0.25, 0), rotation],
        [qml.expval(qml.X(0) - 0.25 * sine * qml.I(0))],
        trainable_params=[1],
    )
    assert_scalar_noisy_products(device, tape, 0.75 * np.sin(theta), np.cos(theta))


def test_weight_pruning_keeps_gradient_of_the_lower_weight_branch():
    tape = qml.tape.QuantumScript(
        [qml.RY(0.4, 0), qml.AmplitudeDamping(0.25, 1)],
        [qml.expval(qml.Z(0) @ qml.Z(1))],
        trainable_params=[0],
    )
    device = qml.device("pauliprop.cpu", max_weight=1, gradient_semantics="local_truncated")
    with qml.Tracker(device) as tracker:
        assert_scalar_noisy_products(device, tape, 0.25 * np.cos(0.4), -0.25 * np.sin(0.4))
    assert tracker.history["pauli_stats"][0][0]["discarded_terms"] == 1
    assert tracker.history["pauli_stats"][0][0]["discarded_l1"] == 0.75


def test_depolarized_target_has_zero_gradient_but_spectator_remains_active():
    tape = qml.tape.QuantumScript(
        [qml.RY(0.4, 0), qml.RY(0.6, 1), qml.DepolarizingChannel(0.75, 1)],
        [qml.expval(qml.Z(0) + qml.Z(1))],
        trainable_params=[0, 1],
    )
    device = qml.device("pauliprop.cpu")
    assert device.compute_derivatives(tape) == pytest.approx((-np.sin(0.4), 0.0), abs=1e-10)


def assert_joint_noisy_products(device, tape, values, jacobian, direction, cotangent):
    values = np.asarray(values)
    assert np.asarray(device.execute(tape)) == pytest.approx(values, abs=1e-10)
    for compute, joint, expected, args in (
        (
            device.compute_derivatives,
            device.execute_and_compute_derivatives,
            jacobian.squeeze(),
            (),
        ),
        (device.compute_jvp, device.execute_and_compute_jvp, jacobian @ direction, (direction,)),
        (device.compute_vjp, device.execute_and_compute_vjp, cotangent @ jacobian, (cotangent,)),
    ):
        assert np.asarray(compute(tape, *args)) == pytest.approx(expected, abs=1e-9)
        joint_values, derivative = joint(tape, *args)
        assert np.asarray(joint_values) == pytest.approx(values, abs=1e-10)
        assert np.asarray(derivative) == pytest.approx(expected, abs=1e-9)


@pytest.mark.parametrize("storage", ["hash", "sorted"])
@pytest.mark.parametrize("threads", [1, 2, 4])
@pytest.mark.parametrize("channel", (qml.DepolarizingChannel, *_M9_NOISE_CHANNELS))
def test_multi_observable_exact_noisy_products_match_default_mixed(storage, threads, channel):
    def circuit(angles):
        qml.RY(angles[0], "left")
        qml.CNOT(["left", "right"])
        qml.AmplitudeDamping(0.25, "right")
        channel(0.3, "left")
        qml.RX(angles[1], "right")
        return (
            qml.expval(qml.X("left") @ qml.X("right")),
            qml.expval(qml.Z("left") @ qml.Y("right")),
            qml.expval(qml.Z("right")),
        )

    angles = pnp.array([0.4, -0.31], requires_grad=True)
    dense = qml.QNode(circuit, qml.device("default.mixed"), diff_method="backprop")
    jacobian = np.asarray(qml.jacobian(lambda p: pnp.stack(dense(p)))(angles))
    tape = qml.tape.make_qscript(circuit)(angles)
    tape.trainable_params = [0, 3]
    device = qml.device("pauliprop.cpu", storage=storage, threads=threads)
    assert_joint_noisy_products(
        device, tape, dense(angles), jacobian, np.array([0.4, -0.2]), np.array([0.6, 0.8, -0.5])
    )


@pytest.mark.parametrize("threads", [1, 4])
@pytest.mark.parametrize(
    ("channel", "z_scale"),
    [(qml.AmplitudeDamping, 0.75), (qml.BitFlip, 0.5), (qml.PhaseFlip, 1), (qml.PhaseDamping, 1)],
)
def test_local_noisy_vjp_keeps_independent_observable_masks(threads, channel, z_scale):
    device = qml.device(
        "pauliprop.cpu", threads=threads, min_abs_coeff=0.3, gradient_semantics="local_truncated"
    )
    theta = 0.4
    tape = qml.tape.QuantumScript(
        [qml.RY(theta, 0), channel(0.25, 0)],
        [qml.expval(scale * qml.Z(0)) for scale in (0.2, 0.25, 1.0)],
        trainable_params=[0],
    )
    cotangent = np.array([1.0, 1.0, -0.6])
    jacobian = np.array([[0.0], [0.0], [-z_scale * np.sin(theta)]])
    values = (0.0, 0.0, z_scale * np.cos(theta))
    assert_joint_noisy_products(device, tape, values, jacobian, np.array([0.4]), cotangent)
    combined = tape.copy(measurements=[qml.expval(-0.15 * qml.Z(0))], trainable_params=[0])
    assert device.compute_derivatives(combined) == 0.0


@pytest.mark.parametrize("storage", ["hash", "sorted"])
@pytest.mark.parametrize("channel", (qml.AmplitudeDamping, *_M9_NOISE_CHANNELS))
def test_parallel_workspace_failure_allows_same_device_noisy_retry(storage, channel):
    options = {
        "wires": 13,
        "threads": 4,
        "storage": storage,
        "min_abs_coeff": 0.3,
        "gradient_semantics": "local_truncated",
    }
    capped = qml.device("pauliprop.cpu", max_workspace_bytes=16_384, **options)
    baseline = qml.device("pauliprop.cpu", **options)
    gates = [qml.RY(0.4, 0), channel(0.25, 12)]
    small = qml.tape.QuantumScript(
        gates, [qml.expval(qml.Z(0)), qml.expval(qml.Z(12))], trainable_params=[0]
    )
    words = {
        qml.pauli.PauliWord({wire: "Z" for wire in range(11) if bitmask & (1 << wire)}): 1.0
        for bitmask in range(2048)
    }
    huge = small.copy(
        measurements=[qml.expval(qml.pauli.PauliSentence(words).operation()), *small.measurements],
        trainable_params=[0],
    )
    cotangents = [0.4, -0.5]
    with pytest.raises(RuntimeError, match="max_workspace_bytes"):
        capped.execute(huge)
    with pytest.raises(RuntimeError, match="max_workspace_bytes"):
        capped.execute_and_compute_vjp(huge, [0.2, *cotangents])
    with qml.Tracker(capped) as tracker:
        assert capped.execute(small) == baseline.execute(small)
        actual, gradient = capped.execute_and_compute_vjp(small, cotangents)
    values, expected = baseline.execute_and_compute_vjp(small, cotangents)
    assert actual == values
    assert gradient == pytest.approx(expected)
    assert max(tracker.history["peak_workspace_bytes"]) <= 16_384


@pytest.mark.parametrize("channel", [channel.__name__ for channel in _FIXED_NOISE_CHANNELS])
@pytest.mark.parametrize(("wires", "p"), [([], 0.2), ([0, 1], 0.2), ([2], 0.2), ([0], 1.1)])
def test_actual_bindings_reject_malformed_channel_with_no_observables(channel, wires, p):
    gates = [(channel, wires, p)]
    with pytest.raises(ValueError, match="Noise|wire"):
        _core.execute_native(2, [], gates, [], 0.0, None, None, None)
    with pytest.raises(ValueError, match="Noise|wire"):
        _core.differentiate_native(
            2, [], gates, [], [], (0.0, None, None, None), "exact", 10, None, None
        )


@pytest.mark.parametrize("channel", [channel.__name__ for channel in _FIXED_NOISE_CHANNELS])
@pytest.mark.parametrize(("direction", "cotangents"), [(None, None), ([1.0], None), (None, [])])
def test_actual_binding_refuses_trainable_channel_slots(channel, direction, cotangents):
    with pytest.raises(ValueError, match="Trainable slots"):
        _core.differentiate_native(
            1,
            [],
            [(channel, [0], 0.0)],
            [],
            [0],
            (0.0, None, None, None),
            "exact",
            10,
            direction,
            cotangents,
        )


@pytest.mark.parametrize("probability", [0.0, 0.2, 1.0])
@pytest.mark.parametrize("channel", (qml.AmplitudeDamping, *_M9_NOISE_CHANNELS))
def test_rewind_rejects_noisy_tape_in_all_derivative_apis(probability, channel):
    device = qml.device("pauliprop.cpu", gradient_semantics="approximate_rewind")
    tape = qml.tape.QuantumScript([channel(probability, 0)], [], trainable_params=[])
    assert device.execute(tape) == ()
    for call, args in (
        (device.compute_derivatives, ()),
        (device.execute_and_compute_derivatives, ()),
        (device.compute_jvp, ([],)),
        (device.execute_and_compute_jvp, ([],)),
        (device.compute_vjp, ([],)),
        (device.execute_and_compute_vjp, ([],)),
    ):
        with pytest.raises(ValueError, match="Rewind does not support (noise|JVP)"):
            call(tape, *args)
    with pytest.raises(ValueError, match="Rewind does not support noise"):
        _core.differentiate_native(
            1,
            [],
            [(channel.__name__, [0], probability)],
            [],
            [],
            (0.0, None, None, None),
            "approximate_rewind",
            10,
            None,
            None,
        )


def test_best_does_not_fall_back_from_noisy_rewind():
    device = qml.device("pauliprop.cpu", gradient_semantics="approximate_rewind")

    @qml.qnode(device, diff_method="best")
    def circuit(theta):
        qml.RY(theta, 0)
        qml.AmplitudeDamping(0.2, 0)
        return qml.expval(qml.Z(0))

    with pytest.raises(ValueError, match="Rewind does not support noise"):
        qml.grad(circuit)(pnp.array(0.4, requires_grad=True))


@pytest.mark.parametrize(
    "channel",
    [
        lambda: qml.adjoint(qml.AmplitudeDamping(0.2, 0)),
        lambda: qml.ctrl(qml.DepolarizingChannel(0.2, 0), control=1),
        lambda: qml.QubitChannel([np.eye(2)], wires=0),
    ],
)
def test_unsupported_channel_variants_fail_on_direct_and_qnode_paths(channel):
    device = qml.device("pauliprop.cpu")
    tape = qml.tape.QuantumScript([channel()], [qml.expval(qml.Z(0))])
    with pytest.raises(ValueError, match="Unsupported operation"):
        device.execute(tape)

    @qml.qnode(device, diff_method=None)
    def circuit():
        channel()
        return qml.expval(qml.Z(0))

    with pytest.raises(ValueError, match="Unsupported operation"):
        circuit()


def test_noisy_qnode_preserves_shared_composite_rotation_chain_rule():
    def circuit(theta):
        qml.Rot(theta, theta**2, -0.2, 0)
        qml.AmplitudeDamping(0.3, 0)
        qml.RY(theta, 0)
        return qml.expval(qml.X(0))

    theta = pnp.array(0.4, requires_grad=True)
    dense = qml.QNode(circuit, qml.device("default.mixed"), diff_method="backprop")
    actual = qml.QNode(circuit, qml.device("pauliprop.cpu"), diff_method="device")
    assert actual(theta) == pytest.approx(dense(theta), abs=1e-10)
    assert qml.grad(actual)(theta) == pytest.approx(qml.grad(dense)(theta), abs=1e-10)


@pytest.mark.parametrize(
    ("channel", "z_scale"),
    [(qml.AmplitudeDamping, 0.75), (qml.BitFlip, 0.5), (qml.PhaseFlip, 1), (qml.PhaseDamping, 1)],
)
def test_noisy_torch_native_gradient(channel, z_scale):
    torch = pytest.importorskip("torch")

    @qml.qnode(
        qml.device("pauliprop.cpu"), interface="torch", diff_method="device", device_vjp=True
    )
    def circuit(theta):
        qml.RY(theta, 0)
        channel(0.25, 0)
        return qml.expval(qml.Z(0))

    theta = torch.tensor(0.4, dtype=torch.float64, requires_grad=True)
    assert float(torch.autograd.grad(circuit(theta), theta)[0]) == pytest.approx(
        -z_scale * np.sin(0.4)
    )


@pytest.mark.parametrize(
    ("channel", "probability", "z_scale"),
    [
        (qml.DepolarizingChannel, 0.375, 0.5),
        (qml.BitFlip, 0.25, 0.5),
        (qml.PhaseFlip, 0.25, 1),
        (qml.PhaseDamping, 0.25, 1),
    ],
)
def test_noisy_jax_non_jit_native_gradient(channel, probability, z_scale):
    jax = pytest.importorskip("jax")

    @qml.qnode(qml.device("pauliprop.cpu"), interface="jax", diff_method="device")
    def circuit(theta):
        qml.RY(theta, 0)
        channel(probability, 0)
        return qml.expval(qml.Z(0))

    with jax.experimental.enable_x64():
        theta = jax.numpy.array(0.4)
        assert float(jax.grad(circuit)(theta)) == pytest.approx(-z_scale * np.sin(0.4))


@pytest.mark.parametrize("storage", ["hash", "sorted"])
@pytest.mark.parametrize(
    ("channel", "z_scale"), [(qml.BitFlip, 0.5), (qml.PhaseFlip, 1.0), (qml.PhaseDamping, 1.0)]
)
def test_m9_local_gradients_at_active_fixed_mask(storage, channel, z_scale):
    device = qml.device(
        "pauliprop.cpu", storage=storage, min_abs_coeff=0.3, gradient_semantics="local_truncated"
    )
    angles = np.array([0.23, -0.2])

    def make_tape(parameters):
        return qml.tape.QuantumScript(
            [qml.RY(parameters[0], 0), channel(0.25, 0), qml.RY(parameters[1], 0)],
            [qml.expval(qml.Z(0))],
            trainable_params=[0, 2],
        )

    def fixed_mask_value(parameters):
        before, after = parameters
        # The two X branches are pruned. The channel preserves the remaining Z branch.
        discarded_l1 = abs(np.sin(after)) + abs(z_scale * np.cos(after) * np.sin(before))
        with qml.Tracker(device) as tracker:
            value = device.execute(make_tape(parameters))
        stats = tracker.history["pauli_stats"][0][0]
        assert stats["discarded_terms"] == 2
        assert stats["discarded_l1"] == pytest.approx(discarded_l1, abs=1e-12)
        return value

    value = z_scale * np.prod(np.cos(angles))
    jacobian = -z_scale * np.sin(angles) * np.cos(angles[::-1])
    direction = np.array([0.6, -0.2])
    tape = make_tape(angles)
    actual, derivatives = device.execute_and_compute_derivatives(tape)
    assert actual == pytest.approx(value, abs=1e-12)
    assert derivatives == pytest.approx(jacobian, abs=1e-9)
    assert device.compute_jvp(tape, direction) == pytest.approx(jacobian @ direction, abs=1e-9)
    assert device.compute_vjp(tape, -0.4) == pytest.approx(-0.4 * jacobian, abs=1e-9)
    for step in (1e-3, 1e-4, 1e-5, 1e-6, 1e-7):
        for index, direction in enumerate(np.eye(2)):
            numerical = (
                fixed_mask_value(angles + step * direction)
                - fixed_mask_value(angles - step * direction)
            ) / (2 * step)
            assert numerical == pytest.approx(jacobian[index], abs=5e-8)


@pytest.mark.parametrize("storage", ["hash", "sorted"])
@pytest.mark.parametrize("channel", _M9_NOISE_CHANNELS)
@pytest.mark.parametrize("width", [None, 65, 129, 257, 512])
def test_m9_mixed_measurements_across_limbs_match_dense_oracle(storage, channel, width):
    def circuit(theta):
        qml.RY(theta, "target")
        qml.CNOT(["target", "spectator"])
        channel(0.25, "target")
        qml.RX(0.4, "target")
        return (
            qml.expval(qml.Z("target") @ qml.Z("spectator")),
            qml.probs(wires=["spectator", "target"]),
            qml.var(qml.X("target") + 0.2 * qml.Z("spectator")),
        )

    wires = None if width is None else ["spectator", *range(width - 2), "target"]
    ours = qml.device("pauliprop.cpu", wires=wires, storage=storage)
    dense = qml.device("default.mixed", wires=["target", "spectator"])
    actual = qml.QNode(circuit, ours, diff_method=None)(0.71)
    expected = qml.QNode(circuit, dense, diff_method=None)(0.71)
    for left, right in zip(actual, expected, strict=True):
        assert left == pytest.approx(right, abs=1e-10)


@pytest.mark.parametrize("channel", _M9_NOISE_CHANNELS)
@pytest.mark.parametrize("method", ["device", "best", "parameter-shift", "finite-diff"])
def test_m9_exact_products_match_dense_gradients(channel, method):
    def circuit(parameters):
        qml.RY(parameters[0], 0)
        channel(0.25, 0)
        qml.RY(parameters[1], 0)
        return qml.expval(qml.Z(0)), qml.expval(qml.X(0) + 0.4 * qml.Z(0))

    angles = pnp.array([0.31, 0.42], requires_grad=True)
    dense = qml.QNode(circuit, qml.device("default.mixed"), diff_method="backprop")
    jacobian = np.asarray(qml.jacobian(lambda p: pnp.stack(dense(p)))(angles))
    assert np.all(np.abs(jacobian[0]) > 0.1)
    device = qml.device("pauliprop.cpu")
    tape = qml.tape.make_qscript(circuit)(angles)
    tape.trainable_params = [0, 2]
    direction = np.array([0.4, -0.2])
    cotangent = np.array([0.6, -0.5])
    assert_joint_noisy_products(device, tape, dense(angles), jacobian, direction, cotangent)

    qnode = qml.QNode(circuit, device, diff_method=method)
    tolerance = 1e-7 if method == "finite-diff" else 1e-9
    actual = qml.jacobian(lambda p: pnp.stack(qnode(p)))(angles)
    assert actual == pytest.approx(jacobian, abs=tolerance)


@pytest.mark.parametrize("storage", ["hash", "sorted"])
@pytest.mark.parametrize(
    ("operations", "derivative"),
    [
        ([qml.BitFlip(0.25, 0), qml.RX(0.0, 0)], -0.5),
        ([qml.H(0), qml.PhaseDamping(0.75, 0), qml.RZ(0.0, 0)], 0.5),
    ],
)
def test_m9_zero_primal_keeps_scaled_rotation_derivative(storage, operations, derivative):
    tape = qml.tape.QuantumScript(operations, [qml.expval(qml.Y(0))], trainable_params=[1])
    device = qml.device("pauliprop.cpu", storage=storage)
    expected = pytest.approx((0.0, derivative), abs=1e-12)
    assert device.execute_and_compute_derivatives(tape) == expected
    assert device.compute_jvp(tape, 1.0) == pytest.approx(derivative, abs=1e-12)


@pytest.mark.parametrize("storage", ["hash", "sorted"])
def test_full_phase_damping_erases_coherence_and_keeps_populations(storage):
    # This endpoint uses the exact dephasing channel. PennyLane adds epsilon to its
    # Kraus sqrt at gamma=1, which makes the dense oracle leave a small coherence.
    tape = qml.tape.QuantumScript(
        [qml.RY(np.pi / 3, 0), qml.PhaseDamping(1.0, 0)],
        [qml.expval(qml.X(0)), qml.expval(qml.Y(0)), qml.probs(wires=0)],
        trainable_params=[0],
    )
    device = qml.device("pauliprop.cpu", storage=storage)
    with qml.Tracker(device) as tracker:
        values, jacobian = device.execute_and_compute_derivatives(tape)
    assert values[:2] == (0.0, 0.0)
    assert values[2] == pytest.approx((0.75, 0.25), abs=1e-12)
    assert jacobian[:2] == (0.0, 0.0)
    assert jacobian[2] == pytest.approx((-np.sqrt(3) / 4, np.sqrt(3) / 4), abs=1e-12)
    stats = tracker.history["pauli_stats"][0]
    assert [measurement["generated_terms"] for measurement in stats[:2]] == [0, 0]


@pytest.mark.parametrize("max_weight", [None, 1])
@pytest.mark.parametrize(
    ("channel", "probability", "preparation", "measurement", "surviving_gradient"),
    [
        (qml.BitFlip, 0.5, [qml.H(0)], qml.Z, -1.0),
        (qml.PhaseFlip, 0.5, [], qml.X, 1.0),
        (qml.PhaseDamping, 1.0, [], qml.X, 1.0),
    ],
)
@pytest.mark.parametrize("noise_first", [False, True])
def test_m9_strict_zero_mapping_depends_on_gate_order(
    max_weight, channel, probability, preparation, measurement, surviving_gradient, noise_first
):
    options = (
        {}
        if max_weight is None
        else {"max_weight": max_weight, "gradient_semantics": "local_truncated"}
    )
    device = qml.device("pauliprop.cpu", **options)
    rotation = qml.RY(0.0, 0)
    noise = channel(probability, 0)
    gates = [noise, rotation] if noise_first else [rotation, noise]
    tape = qml.tape.QuantumScript(
        [*preparation, *gates], [qml.expval(measurement(0))], trainable_params=[int(noise_first)]
    )
    derivative = surviving_gradient if noise_first else 0.0
    assert_scalar_noisy_products(device, tape, 0.0, derivative)


@pytest.mark.parametrize(
    ("channel", "probability", "preparation", "measurement"),
    [
        (qml.BitFlip, 0.25, [], qml.Z),
        (qml.PhaseFlip, 0.25, [qml.H(0)], qml.X),
        (qml.PhaseDamping, 0.75, [qml.H(0)], qml.X),
    ],
)
def test_m9_exact_threshold_boundary_preserves_equal_coefficient(
    channel, probability, preparation, measurement
):
    tape = qml.tape.QuantumScript(
        [*preparation, channel(probability, 0)], [qml.expval(0.5 * measurement(0))]
    )
    for threshold, expected in (
        (np.nextafter(0.25, 0), 0.25),
        (0.25, 0.25),
        (np.nextafter(0.25, 1), 0.0),
    ):
        device = qml.device("pauliprop.cpu", max_weight=1, min_abs_coeff=float(threshold))
        assert device.execute(tape) == expected


@pytest.mark.parametrize("storage", ["hash", "sorted"])
@pytest.mark.parametrize("channel", _M9_NOISE_CHANNELS)
def test_m9_single_measurement_active_candidates_workspace_retry(storage, channel):
    gates = [channel(0.25, 12)]
    words = {}
    for bits in range(1024):
        spectators = {wire: "Z" for wire in range(10) if bits & (1 << wire)}
        for factor in "XYZ":
            words[qml.pauli.PauliWord({**spectators, 12: factor})] = 0.25
    large = qml.tape.QuantumScript(gates, [qml.expval(qml.pauli.PauliSentence(words).operation())])
    small = large.copy(measurements=[qml.expval(qml.Z(0))])
    serial = qml.device("pauliprop.cpu", wires=13, storage=storage)
    with qml.Tracker(serial) as tracker:
        expected = serial.execute(large)
    peak = tracker.history["peak_workspace_bytes"][0]
    assert tracker.history["pauli_stats"][0][0]["generated_terms"] == len(words)
    assert (
        qml.device("pauliprop.cpu", wires=13, storage=storage, threads=4).execute(large) == expected
    )

    for threads, cap in ((1, peak - 1), (4, 16_384)):
        device = qml.device(
            "pauliprop.cpu", wires=13, storage=storage, threads=threads, max_workspace_bytes=cap
        )
        with pytest.raises(RuntimeError, match="max_workspace_bytes"):
            device.execute(large)
        assert device.execute(small) == 1.0
