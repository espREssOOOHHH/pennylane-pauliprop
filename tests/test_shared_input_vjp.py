"""M12 terminal contractions, T66–T69."""

import numpy as np
import pennylane as qml
import pytest
from pennylane_pauliprop import CorrelatedXXFlip


@pytest.mark.parametrize("width", [2, 64, 65, 128, 129, 256, 257, 512])
def test_t66_zeros(width):
    dev = qml.device("pauliprop.cpu", wires=width)
    for factor, hadamard, index, value in [
        (qml.Z, False, 0, 1),
        (qml.Z, True, -1, -1),
        (qml.X, False, 0, 0),
        (qml.Y, True, 0, 0),
    ]:
        tape = qml.tape.QuantumScript([], [qml.expval(qml.X(0) @ factor(width - 1))])
        dx, dw = dev.shared_vjp(
            tape, np.zeros((1, width)), [[1]], hadamard=hadamard, return_input_grad=True
        )
        expected = np.zeros((1, width))
        expected[0, index] = value
        np.testing.assert_array_equal(dx, expected)
        assert dw.shape == (0,)


def test_t66_scaled():
    tape = qml.tape.QuantumScript(
        [], [qml.expval(1e300 * (qml.X(0) @ qml.X(1) @ qml.X(2)))], trainable_params=[]
    )
    dx = qml.device("pauliprop.cpu").shared_input_vjp(tape, [[1e-200] * 3], [[1.0]])
    np.testing.assert_allclose(dx, [[1e-100] * 3], atol=0, rtol=1e-13)


@pytest.mark.parametrize("batch", [1, 2, 8, 16, 32, 64])
@pytest.mark.parametrize("hadamard", [False, True])
def test_t67_shift(batch, hadamard):
    dev = qml.device("pauliprop.cpu", wires=["a", "b"], max_gradient_terms=0, checkpoint_interval=1)
    rng = np.random.default_rng(66)
    x = rng.normal(size=(batch, 2))
    g = rng.normal(size=(batch, 2))
    tape = qml.tape.QuantumScript(
        [
            qml.CNOT(["a", "b"]),
            qml.RY(0.2, "b"),
            qml.AmplitudeDamping(0.13, "a"),
            CorrelatedXXFlip(0.25, ["a", "b"]),
        ],
        [qml.expval(qml.Z("a")), qml.expval(qml.X("a") @ qml.X("b"))],
        trainable_params=[0],
    )
    with qml.Tracker(dev) as tracker:
        dx = dev.shared_input_vjp(tape, x, g, hadamard=hadamard)
    for key, expected in dict(
        native_propagations=2, trace_builds=0, recomputed_steps=0, input_vjp_contractions=batch * 2
    ).items():
        assert tracker.history[key] == [expected]
    for j, offset in enumerate(np.eye(2) * np.pi / 2):
        delta = dev.shared_forward(tape, x + offset, hadamard=hadamard) - dev.shared_forward(
            tape, x - offset, hadamard=hadamard
        )
        np.testing.assert_allclose(dx[:, j], (delta * g).sum(1) / 2, atol=1e-12)


@pytest.mark.parametrize("interval", [None, 1, 2, 16, 99])
def test_t68_joint(interval):
    dev = qml.device("pauliprop.cpu", checkpoint_interval=interval)
    tape = qml.tape.QuantumScript(
        [qml.RY(0.0, 0), qml.Identity(0), qml.RY(0.3, 0), qml.RY(-0.3, 0)], [qml.expval(qml.X(0))]
    )
    with qml.Tracker(dev) as tracker:
        dx, dw = dev.shared_vjp(tape, [[0]], [[1]], return_input_grad=True)
    np.testing.assert_allclose(dx, [[1.0]])
    np.testing.assert_allclose(dw, [1.0, 1.0, 1.0])
    assert tracker.history["native_propagations"] == tracker.history["trace_builds"] == [1]
    assert tracker.history["recomputed_steps"] == [3 if interval is not None else 0]
    with pytest.raises(ValueError):
        dev.shared_vjp(tape, [[0]], [[1]], return_input_grad=1)


@pytest.mark.parametrize("joint", [True, False])
def test_t69_pmr_and_threads(joint):
    tape = qml.tape.QuantumScript(
        [qml.RY(0.2, 0), qml.CNOT([0, 1]), qml.RX(0.1, 1)],
        [qml.expval(qml.X(0)), qml.expval(qml.Z(1))],
    )
    data = np.random.default_rng(69).normal(size=(32, 2))

    dev = qml.device("pauliprop.cpu", wires=2, checkpoint_interval=2)

    def run(cap=None, threads=1):
        dev.threads = threads
        dev.max_workspace_bytes = cap
        with qml.Tracker(dev) as tracker:
            dx = (
                dev.shared_vjp(tape, data, data, return_input_grad=True)
                if joint
                else dev.shared_input_vjp(tape, data, data)
            )
        return (
            dx,
            tracker.history["peak_workspace_bytes"][0],
            tracker.history["pauli_stats"],
            tracker.history["recomputed_steps"],
        )

    expected, peak, stats, replay = run()
    with pytest.raises(RuntimeError, match="max_workspace_bytes"):
        run(peak - 1)
    for threads in (1, 2, 4, 8):
        if threads > 1:
            with pytest.raises(RuntimeError, match="max_workspace_bytes"):
                run(1, threads)
        actual, _, history, recomputed = run(peak if threads == 1 else None, threads)
        assert history == stats and recomputed == replay
        if joint:
            for a, b in zip(actual, expected, strict=True):
                np.testing.assert_array_equal(a, b)
        else:
            np.testing.assert_array_equal(actual, expected)


def test_t69_overflow_retry():
    dev = qml.device("pauliprop.cpu", threads=2)
    tape = qml.tape.QuantumScript(
        [], [qml.expval(qml.X(0)), qml.expval(1e300 * qml.X(0))], trainable_params=[]
    )
    with qml.Tracker(dev) as tracker:
        with pytest.raises(OverflowError):
            dev.shared_input_vjp(tape, [[0]], [[0, 1e100]])
        assert not tracker.history
        np.testing.assert_array_equal(dev.shared_input_vjp(tape, [[0]], [[1, 0]]), [[1]])


@pytest.mark.parametrize("hadamard", [True, False])
def test_t68_dense(hadamard):
    x = np.array([[0.12, 0.34], [-0.23, 0.54]])
    theta = np.array([0.3, -0.25])
    g = np.array([[1.1, -0.4], [0.3, 0.7]])

    def ops(a):
        return [qml.RY(a[0], 0), qml.CNOT([0, 1]), qml.RX(a[1], 1), qml.AmplitudeDamping(0.2, 0)]

    def obs():
        return [qml.expval(qml.Z(0) @ qml.Z(1)), qml.expval(qml.X(0) @ qml.X(1))]

    tape = qml.tape.QuantumScript(
        [*ops(theta), CorrelatedXXFlip(0.25, [0, 1])], obs(), trainable_params=[0, 1]
    )
    dev = qml.device("pauliprop.cpu", wires=2, checkpoint_interval=2)
    dx, dw = dev.shared_vjp(tape, x, g, hadamard=hadamard, return_input_grad=True)
    dense = qml.device("default.mixed", wires=2)
    flip = np.kron(qml.X.compute_matrix(), qml.X.compute_matrix())

    def loss(inputs, params):
        total = 0.0
        for sample, weights in zip(inputs, g, strict=True):
            prefix = [qml.H(0), qml.H(1)] if hadamard else []
            prefix.extend(qml.RY(a, i) for i, a in enumerate(sample))
            channel = qml.QubitChannel([np.sqrt(0.75) * np.eye(4), 0.5 * flip], wires=[0, 1])
            script = qml.tape.QuantumScript(
                [*prefix, *ops(params), channel], obs(), trainable_params=[]
            )
            total += np.dot(weights, dense.execute(script))
        return total

    for h in (1e-4, 1e-5):
        for i in np.ndindex(x.shape):
            delta = np.zeros_like(x)
            delta[i] = h
            assert dx[i] == pytest.approx(
                (loss(x + delta, theta) - loss(x - delta, theta)) / (2 * h), abs=1e-8
            )
        for i, delta in enumerate(h * np.eye(2)):
            assert dw[i] == pytest.approx(
                (loss(x, theta + delta) - loss(x, theta - delta)) / (2 * h), abs=1e-8
            )


def test_t69_joint_worker_failure_then_same_device_retry():
    dev = qml.device("pauliprop.cpu", wires=1, threads=2, checkpoint_interval=2)
    tape = qml.tape.QuantumScript(
        [qml.RY(0.0, 0)] * 3,
        [qml.expval(qml.X(0)), qml.expval(1e300 * qml.X(0))],
        trainable_params=[0, 1, 2],
    )
    with qml.Tracker(dev) as tracker:
        with pytest.raises(OverflowError):
            dev.shared_vjp(tape, [[0]], [[0, 1e100]], return_input_grad=True)
        assert not tracker.history
        dx, dw = dev.shared_vjp(tape, [[0]], [[1, 0]], return_input_grad=True)
    np.testing.assert_array_equal(dx, [[1.0]])
    np.testing.assert_array_equal(dw, [1.0, 1.0, 1.0])
    assert tracker.history["recomputed_steps"] == [6]
    assert tracker.history["input_vjp_contractions"] == [2]


@pytest.mark.parametrize("last", [qml.X, qml.Y])
def test_t66_late_zero_precedes_underflow(last):
    dev = qml.device("pauliprop.cpu", wires=65)
    tape = qml.tape.QuantumScript([], [qml.expval(qml.X(0) @ qml.X(1) @ last(64))])
    x = np.full((1, 65), 1e-200)
    x[0, 64] = 0
    if last is qml.X:
        x[0, 1] = 1e-130
        # A second exact zero makes every partial zero too.
        tape = qml.tape.QuantumScript([], [qml.expval(qml.X(0) @ qml.X(1) @ qml.X(2) @ last(64))])
        x[0, 2] = 0
    dx, dw = dev.shared_vjp(tape, x, [[1.0]], return_input_grad=True)
    np.testing.assert_array_equal(dx, np.zeros_like(x))
    assert dw.shape == (0,)


def test_t66_signed_subnormal():
    tape = qml.tape.QuantumScript([], [qml.expval(qml.X(0) @ qml.X(1))])
    tiny = np.nextafter(0.0, 1.0)
    dev = qml.device("pauliprop.cpu", wires=2)
    dx = dev.shared_input_vjp(tape, [[0.0, -tiny]], [[1.0]])
    assert dx[0, 0] == -tiny
    rounded = dev.shared_input_vjp(tape, [[0.0, -tiny]], [[0.25]])
    np.testing.assert_array_equal(rounded, [[0.0, 0.0]])


def test_t68_equal_cotangents_ill_conditioned():
    dev = qml.device("pauliprop.cpu", wires=1)
    tape = qml.tape.QuantumScript([qml.RY(0.0, 0)], [qml.expval(qml.X(0)), qml.expval(qml.X(0))])
    dx, dw = dev.shared_vjp(
        tape, [[0.0], [np.pi / 2]], [[1e16, -1e16], [1e16, 0.0]], return_input_grad=True
    )
    residual = 1e16 * np.cos(np.pi / 2)
    np.testing.assert_allclose(dx, [[0.0], [residual]], atol=0, rtol=1e-14)
    # A single rounded seed may lose the small residual before cancellation.
    assert dw[0] == 0.0 or dw[0] == pytest.approx(residual)


@pytest.mark.parametrize("interval", [2, 16, 99])
def test_t68_wide_noisy_joint_parity(interval):
    dev = qml.device("pauliprop.cpu", wires=512, threads=4, checkpoint_interval=interval)
    tape = qml.tape.QuantumScript(
        [qml.RY(0.13, 0), qml.CNOT([0, 511]), CorrelatedXXFlip(0.25, [0, 511]), qml.RX(0.2, 511)],
        [qml.expval(qml.Z(511)), qml.expval(qml.X(0) @ qml.X(511))],
        trainable_params=[0, 2],
    )
    rng = np.random.default_rng(68)
    x = np.repeat(rng.normal(size=(16, 512)), 2, axis=0)
    g = rng.normal(size=(32, 2))
    with qml.Tracker(dev) as tracker:
        dx, dw = dev.shared_vjp(tape, x, g, return_input_grad=True)
        weights = dev.shared_vjp(tape, x, g)
    np.testing.assert_array_equal(dx, dev.shared_input_vjp(tape, x, g))
    np.testing.assert_array_equal(dw, weights)
    for name in ("pauli_stats", "recomputed_steps", "trace_builds", "native_propagations"):
        joint, legacy = tracker.history[name]
        assert joint == legacy


@pytest.mark.parametrize("width", [19, 20, 21, 32])
@pytest.mark.parametrize("interval", [None, 1])
def test_t68_half_pi_products(width, interval):
    from decimal import Decimal, localcontext

    dev = qml.device("pauliprop.cpu", wires=width, checkpoint_interval=interval, threads=2)
    word = qml.prod(*(qml.X(i) for i in range(width)))
    tape = qml.tape.QuantumScript([qml.RY(0.0, 0)], [qml.expval(word), qml.expval(qml.X(0))])
    for angle in (np.pi / 2, np.nextafter(np.pi / 2, np.inf), np.pi / 2 - 1e-10):
        x = np.full((1, width), angle)
        with localcontext() as ctx:
            ctx.prec = 100
            partial = float(
                -Decimal(float(np.sin(angle))) * Decimal(float(np.cos(angle))) ** (width - 1)
            )
        for single in (0.0, 1.0):
            g = [[1.0, single]]
            expected = np.full_like(x, partial)
            expected[0, 0] -= single * np.sin(angle)
            dx, dw = dev.shared_vjp(tape, x, g, hadamard=True, return_input_grad=True)
            np.testing.assert_allclose(dx, expected, rtol=1e-13, atol=0)
            np.testing.assert_allclose(dw, expected[0, :1], rtol=1e-13, atol=0)
            np.testing.assert_array_equal(dx, dev.shared_input_vjp(tape, x, g, hadamard=True))
            np.testing.assert_array_equal(dw, dev.shared_vjp(tape, x, g, hadamard=True))


@pytest.mark.parametrize("interval", [None, 1])
def test_t68_dual_survives_until_large_derivative(interval):
    dev = qml.device("pauliprop.cpu", wires=2, checkpoint_interval=interval)
    tape = qml.tape.QuantumScript(
        [qml.RY(0.0, 0), qml.RY(0.0, 0)],
        [qml.expval(1e300 * (qml.X(0) @ qml.X(1)))],
        trainable_params=[0],
    )
    x = [[0.0, 1e-100], [0.0, -1e-100]]
    g = [[1e-300], [-1e-300]]
    dx, dw = dev.shared_vjp(tape, x, g, return_input_grad=True)
    np.testing.assert_allclose(dx, [[1e-100, 0.0]] * 2, rtol=1e-13, atol=0)
    np.testing.assert_allclose(dw, [2e-100], rtol=1e-13, atol=0)
