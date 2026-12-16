"""M11.5 audit probes for T59–T63."""

import numpy as np
import pennylane as qml
import pytest


def suffix():
    return qml.tape.QuantumScript(
        [qml.RY(0.0, 0)], [qml.expval(qml.X(0)), qml.expval(qml.X(0) @ qml.Z(1))]
    )


@pytest.mark.parametrize("threads", [1, 4])
@pytest.mark.parametrize("interval", [None, 2])
def test_t62_dynamic_range(threads, interval):
    dev = qml.device("pauliprop.cpu", wires=2, threads=threads, checkpoint_interval=interval)
    for sign in (-1, 1):
        for weights in ([[1e16, -1e16], [1, 0]], [[-1e16, 1e16], [0, 1]]):
            with pytest.raises(ValueError, match="dynamic range"):
                dev.shared_vjp(suffix(), np.zeros((2, 2)), sign * np.array(weights))
    assert dev.shared_vjp(suffix(), np.zeros((2, 2)), [[1, -1], [1, 0]])[0] == 1


def test_t59_scaled_overlap():
    obs = [qml.expval(1e300 * (qml.X(0) @ qml.X(1)))]
    tape = qml.tape.QuantumScript([qml.RY(1e-200, i) for i in range(2)], obs, trainable_params=[])
    dev = qml.device("pauliprop.cpu", wires=2)
    folded = qml.device("pauliprop.cpu", wires=2, product_prefix=2)
    empty = qml.tape.QuantumScript([], obs, trainable_params=[])
    for value in (folded.execute(tape), dev.shared_forward(empty, [[1e-200] * 2])[0, 0]):
        assert value == pytest.approx(1e-100, rel=1e-13, abs=0)
    active = qml.tape.QuantumScript([qml.RY(0.0, 0)], obs, trainable_params=[0])
    result = dev.shared_vjp(active, [[0.0, 1e-100]], [[1e-300]])
    assert result[0] == pytest.approx(1e-100, rel=1e-13, abs=0)


@pytest.mark.parametrize("threads", [1, 2, 4, 8])
def test_t63_worker_and_consume_retry(threads):
    dev = qml.device("pauliprop.cpu", wires=2, threads=threads)
    with qml.Tracker(dev) as tracker:
        for weights in ([[0, 1e308], [0, 1e308]], [[1e308, 1e308], [0, 0]]):
            with pytest.raises(OverflowError):
                dev.shared_vjp(suffix(), np.zeros((2, 2)), weights)
        assert not tracker.history
        assert dev.shared_vjp(suffix(), [[0, 0]], [[1, 0]])[0] == 1


@pytest.mark.parametrize("batch", [1, 32, 64])
@pytest.mark.parametrize("interval", [None, 1, 2, 99])
def test_t63_pmr(batch, interval):
    tape = qml.tape.QuantumScript([qml.RY(0.1, 0) for _ in range(5)], suffix().measurements)
    for name, args in [("shared_forward", ()), ("shared_vjp", (np.zeros((batch, 2)),))]:

        def run(cap, method=name, tail=args):
            dev = qml.device(
                "pauliprop.cpu", wires=2, checkpoint_interval=interval, max_workspace_bytes=cap
            )
            with qml.Tracker(dev) as tracker:
                values = getattr(dev, method)(tape, np.zeros((batch, 2)), *tail)
            return values, tracker.history["peak_workspace_bytes"][0]

        expected, peak = run(None)
        with pytest.raises(RuntimeError, match="max_workspace_bytes"):
            run(peak - 1)
        np.testing.assert_array_equal(run(peak)[0], expected)


def test_t60_qnode():
    dev = qml.device("pauliprop.cpu", wires=2, product_prefix=2, checkpoint_interval=2)

    def circuit(theta):
        qml.H(0)
        qml.RY(0.21, 0)
        qml.Rot(theta, -theta, 2 * theta, 0)
        qml.CNOT([0, 1])
        return qml.expval(qml.Z(0)), qml.probs(wires=[1, 0])

    def loss(device, method):
        node = qml.QNode(circuit, device, diff_method=method)

        def evaluate(theta):
            value, prob = node(theta)
            return value + 0.3 * prob[0]

        return evaluate

    theta = qml.numpy.array(0.31, requires_grad=True)
    ref = loss(qml.device("default.qubit", wires=2), "backprop")
    for method in ("device", "parameter-shift", "finite-diff"):
        assert qml.grad(loss(dev, method))(theta) == pytest.approx(qml.grad(ref)(theta), abs=2e-6)
