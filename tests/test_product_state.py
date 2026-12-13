"""M11.5a product-state overlap and exact derivatives."""

import numpy as np
import pennylane as qml
import pytest


@pytest.mark.parametrize("width", [1, 64, 65, 128, 129, 256, 257, 512])
@pytest.mark.parametrize("first", [True, False])
def test_t59_order(width, first):
    i = width - 1
    ops = [qml.H(i), qml.RY(0.37, i)]
    if not first:
        ops.reverse()
    tape = qml.tape.QuantumScript(
        [qml.BasisState(np.array([1]), [i]), *ops],
        [qml.expval(p(i)) for p in (qml.I, qml.X, qml.Y, qml.Z)],
        trainable_params=[],
    )
    dev = qml.device("pauliprop.cpu", wires=width, product_prefix=2)
    oracle = qml.device("default.qubit", wires=1).execute(qml.map_wires(tape, {i: 0})[0][0])
    np.testing.assert_allclose(dev.execute(tape), oracle, atol=1e-12, rtol=1e-10)


@pytest.mark.parametrize("interval", [None, 1, 2, 16, 100])
def test_t60_products(interval):
    tape = qml.tape.QuantumScript(
        [
            qml.RY(0.0, "b"),
            qml.H("a"),
            qml.RY(0.0, "b"),
            qml.CNOT(["b", "a"]),
            qml.RX(0.2, "a"),
            qml.PhaseFlip(0.1, "b"),
        ],
        [qml.expval(qml.X("b")), qml.expval(qml.Z("a"))],
        trainable_params=[1, 2],
    )
    old = qml.device("pauliprop.cpu")
    dev = qml.device("pauliprop.cpu", product_prefix=2, checkpoint_interval=interval)
    for method, args in [
        ("execute", ()),
        ("compute_derivatives", ()),
        ("compute_jvp", ([0.3, -0.4],)),
        ("compute_vjp", ([0.3, -0.4],)),
    ]:
        np.testing.assert_allclose(
            getattr(dev, method)(tape, *args),
            getattr(old, method)(tape, *args),
            atol=1e-12,
            rtol=1e-10,
        )
    assert dev.compute_derivatives(tape)[0][0] == pytest.approx(0.8)


def test_t59_rejections():
    for kwargs in [
        dict(max_weight=1),
        dict(min_abs_coeff=0.1),
        dict(gradient_semantics="local_truncated"),
    ]:
        with pytest.raises(ValueError):
            qml.device("pauliprop.cpu", product_prefix=1, **kwargs)
    dev = qml.device("pauliprop.cpu", product_prefix=1)
    for ops in [[], [qml.CNOT([0, 1])], [qml.RY(0.1, 0)]]:
        with pytest.raises(ValueError, match="prefix"):
            dev.execute(qml.tape.QuantumScript(ops, [qml.expval(qml.Z(0))]))


@pytest.mark.parametrize("batch", [1, 2, 8, 16, 32, 64])
@pytest.mark.parametrize("interval", [None, 2])
def test_t61_t62_shared(batch, interval):
    rng = np.random.default_rng(59)
    angles = rng.normal(size=(batch, 2))
    weights = rng.normal(size=(batch, 2))
    ops = [qml.RY(0.0, 1), qml.CNOT([1, 0]), qml.RX(0.41, 0)]
    obs = [qml.expval(qml.X(1) @ qml.X(0)), qml.expval(qml.Z(0))]
    suffix = qml.tape.QuantumScript(ops, obs, trainable_params=[0, 1])
    dev = qml.device("pauliprop.cpu", wires=2, checkpoint_interval=interval, threads=2)
    tapes = [
        qml.tape.QuantumScript([qml.RY(a, 0), qml.RY(b, 1), *ops], obs, trainable_params=[2, 3])
        for a, b in angles
    ]
    with qml.Tracker(dev) as tracker:
        values = dev.shared_forward(suffix, angles)
        grad = dev.shared_vjp(suffix, angles, weights)
    assert tracker.history["native_propagations"] == [2, 2]
    assert tracker.history["reverse_sweeps"] == [0, 2]
    np.testing.assert_allclose(values, dev.execute(tapes), atol=1e-12)
    np.testing.assert_allclose(grad, np.sum(dev.compute_vjp(tapes, weights), axis=0), atol=1e-12)
    np.testing.assert_allclose(
        grad, np.einsum("bm,bmp->p", weights, dev.compute_derivatives(tapes)), atol=1e-12
    )
    np.testing.assert_array_equal(dev.shared_vjp(suffix, angles, weights * 0), [0, 0])


def test_t63_invalid_shared():
    dev = qml.device("pauliprop.cpu", wires=1)
    suffix = qml.tape.QuantumScript([], [qml.expval(qml.Z(0))])
    for data in [[], [[np.nan]], [[0, 0]], [[1j]]]:
        with pytest.raises(ValueError):
            dev.shared_forward(suffix, data)
    for weights in [[[np.inf]], [1], [[1, 2]]]:
        with pytest.raises(ValueError):
            dev.shared_vjp(suffix, [[0]], weights)
    assert dev.shared_vjp(suffix, [[0]], [[1]]).shape == (0,)


def test_t62_shared_parameter_and_noise():
    from pennylane_pauliprop import CorrelatedXXFlip

    def suffix(t):
        return qml.tape.QuantumScript(
            [
                qml.RY(t, "a"),
                qml.CNOT(["a", "b"]),
                qml.RY(t, "b"),
                qml.AmplitudeDamping(0.17, "a"),
                CorrelatedXXFlip(0.25, ["b", "a"]),
            ],
            [qml.expval(qml.Z("b")), qml.expval(qml.Z("a") @ qml.Z("b"))],
            trainable_params=[0, 1],
        )

    inputs = np.array([[0.4, 0.1], [0.3, 0.7]])
    weights = np.array([[0.2, -0.4], [0.3, 0.2]])
    reference = None
    for threads in (1, 2, 4, 8):
        dev = qml.device("pauliprop.cpu", threads=threads, checkpoint_interval=2)

        def loss(t, device=dev):
            return np.sum(weights * device.shared_forward(suffix(t), inputs, hadamard=True))

        grad = dev.shared_vjp(suffix(0.2), inputs, weights, hadamard=True)
        for h in (1e-4, 1e-5, 1e-6):
            assert grad.sum() == pytest.approx((loss(0.2 + h) - loss(0.2 - h)) / (2 * h), abs=1e-8)
        if reference is not None:
            np.testing.assert_array_equal(grad, reference)
        reference = grad


def test_t63_retry():
    tape = qml.tape.QuantumScript([qml.RY(0.1, 0)], [qml.expval(qml.Z(0))])
    dev = qml.device("pauliprop.cpu", max_workspace_bytes=4096)
    with pytest.raises(RuntimeError, match="max_workspace_bytes"):
        dev.shared_vjp(tape, np.zeros((512, 1)), np.ones((512, 1)))
    np.testing.assert_allclose(dev.shared_vjp(tape, [[0]], [[1]]), [-np.sin(0.1)])
    with pytest.raises(ValueError):
        dev.shared_forward(tape, qml.numpy.array([[0.2]], requires_grad=True))
    with pytest.raises(ValueError):
        dev.shared_forward([tape, tape], [[0]])
    with pytest.raises(ValueError):
        dev.shared_forward(qml.tape.QuantumScript([], [qml.probs(wires=0)]), [[0]])


def test_t63_nested_trainable_input():
    dev = qml.device("pauliprop.cpu", wires=1)
    suffix = qml.tape.QuantumScript([qml.RY(0.2, 0)], [qml.expval(qml.Z(0))])
    with pytest.raises(ValueError):
        dev.shared_forward(suffix, [[qml.numpy.array(0.1, requires_grad=True)]])


def test_t61_cross_limb_and_cancellation():
    dev = qml.device("pauliprop.cpu", wires=257)
    suffix = qml.tape.QuantumScript([qml.RY(0.3, 256)], [qml.expval(qml.X(256) @ qml.Z(0))])
    data = np.zeros((2, 257))
    data[:, 0] = 0.2
    data[:, 256] = 0.5
    np.testing.assert_allclose(
        dev.shared_forward(suffix, data), np.full((2, 1), np.sin(0.8) * np.cos(0.2))
    )
    np.testing.assert_array_equal(dev.shared_vjp(suffix, data, [[1], [-1]]), [0])
