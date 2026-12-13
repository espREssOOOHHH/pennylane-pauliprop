"""Synthetic dimension check only. No timing claims or user training data."""

import json

import numpy as np
import pennylane as qml


def train():
    rng = np.random.default_rng(115)
    inputs = rng.normal(size=(32, 8))
    theta = rng.normal(size=16)
    targets = rng.normal(size=(32, 48))
    ops = []
    for layer in range(2):
        ops.extend(qml.RY(theta[8 * layer + i], i) for i in range(8))
        ops.extend(qml.CNOT([i, (i + 1) % 8]) for i in range(layer, 8, 2))
    obs = [qml.expval(axis(i)) for axis in (qml.X, qml.Y, qml.Z) for i in range(8)]
    obs.extend(
        qml.expval(axis(i) @ axis((i + 1) % 8)) for axis in (qml.X, qml.Y, qml.Z) for i in range(8)
    )
    tape = qml.tape.QuantumScript(ops, obs, trainable_params=range(16))
    tapes = [
        qml.tape.QuantumScript(
            [*(qml.RY(a, i) for i, a in enumerate(row)), *ops], obs, trainable_params=range(8, 24)
        )
        for row in inputs
    ]
    dev = qml.device("pauliprop.cpu", wires=8, checkpoint_interval=16)
    expected = np.asarray(dev.execute(tapes))
    baseline = np.sum(dev.compute_vjp(tapes, 2 * (expected - targets) / targets.size), axis=0)
    with qml.Tracker(dev) as tracker:
        values = dev.shared_forward(tape, inputs)
        grad = dev.shared_vjp(tape, inputs, 2 * (values - targets) / targets.size)
    loss = np.mean((values - targets) ** 2)
    for result, ref in [
        (values, expected),
        (loss, np.mean((expected - targets) ** 2)),
        (grad, baseline),
        (theta - 0.01 * grad, theta - 0.01 * baseline),
    ]:
        np.testing.assert_allclose(result, ref, atol=1e-12, rtol=1e-10)
    assert tracker.history["native_propagations"] == [48, 48]
    return dict(
        loss=float(loss),
        max_gradient_error=float(np.max(np.abs(grad - baseline))),
        propagations=tracker.history["native_propagations"],
        replay=tracker.history["recomputed_steps"],
    )


if __name__ == "__main__":
    print(json.dumps(train()))
