"""T70: physical slots stay connected to the classical graph."""

import pennylane as qml
import pytest


def test_t70_torch():
    torch = pytest.importorskip("torch")
    from pennylane_pauliprop.torch import differentiable_shared

    dev = qml.device("pauliprop.cpu", wires=1)
    tape = qml.tape.QuantumScript([qml.RY(0.0, 0) for _ in range(3)], [qml.expval(qml.X(0))])
    x = torch.tensor([[0.1, 0.4], [0.2, 0.3]], dtype=torch.float64, requires_grad=True)
    w = torch.tensor([0.13, 0.21], dtype=torch.float64, requires_grad=True)
    slots = torch.stack([w[0], 2 * w[0], -w[1]])
    y = differentiable_shared(dev, tape, x[:, ::2], slots, hadamard=True)
    ref = torch.cos(x[:, :1] + 3 * w[0] - w[1])
    torch.testing.assert_close(y, ref)
    for actual, expected in zip(
        torch.autograd.grad(y.square().mean(), (x, w)),
        torch.autograd.grad(ref.square().mean(), (x, w)),
        strict=True,
    ):
        torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("train_input", [True, False])
def test_t70_frozen_and_snapshot(train_input):
    torch = pytest.importorskip("torch")
    from pennylane_pauliprop.torch import differentiable_shared

    dev = qml.device("pauliprop.cpu", wires=1)
    tape = qml.tape.QuantumScript([qml.RY(0.1, 0)], [qml.expval(qml.X(0))])
    x = torch.tensor([[0.4]], dtype=torch.float64, requires_grad=train_input)
    w = torch.tensor([0.2], dtype=torch.float64, requires_grad=not train_input)
    with pytest.raises(ValueError):
        differentiable_shared(dev, tape, x.float(), w)
    y = differentiable_shared(dev, tape, x, w)
    dev.max_workspace_bytes = 0
    y.sum().backward()
    result = x.grad if train_input else w.grad
    assert result.item() == pytest.approx(torch.cos(torch.tensor(0.6, dtype=torch.float64)).item())
    assert (w.grad if train_input else x.grad) is None


def test_t70_encoder_and_optimizer():
    torch = pytest.importorskip("torch")
    from pennylane_pauliprop.torch import differentiable_shared

    dev = qml.device("pauliprop.cpu", wires=1)
    template = qml.tape.QuantumScript([qml.RY(0.0, 0), qml.RY(0.0, 0)], [qml.expval(qml.Z(0))])
    data = torch.tensor([[0.2], [-0.7]], dtype=torch.float64)

    def step(native):
        encoder = torch.nn.Linear(1, 1, bias=False, dtype=torch.float64)
        torch.nn.init.constant_(encoder.weight, 0.37)
        param = torch.nn.Parameter(torch.tensor(0.21, dtype=torch.float64))
        optimizer = torch.optim.AdamW([encoder.weight, param], lr=0.001)
        angles = encoder(data)
        angles.retain_grad()
        # A common ancestor feeds both input angles and tied slots.
        slots = torch.stack((param * 2, -param))
        if native:
            prediction = differentiable_shared(dev, template, angles + param, slots)
        else:
            prediction = torch.cos(angles + 2 * param)
        loss = ((prediction - data) ** 2).mean()
        loss.backward()
        optimizer.step()
        return loss, angles.grad, param.grad, encoder.weight.grad, param, encoder.weight

    for actual, expected in zip(step(True), step(False), strict=True):
        torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-12)


def test_t70_mutation_guard():
    torch = pytest.importorskip("torch")
    from pennylane_pauliprop.torch import differentiable_shared

    dev = qml.device("pauliprop.cpu", wires=1)
    tape = qml.tape.QuantumScript([qml.RY(0.0, 0)], [qml.expval(qml.Z(0))])
    angles = torch.ones((2, 1), dtype=torch.float64, requires_grad=True)
    slots = torch.ones(1, dtype=torch.float64, requires_grad=True)
    y = differentiable_shared(dev, tape, angles, slots)
    with torch.no_grad():
        slots.add_(0.1)
    with pytest.raises(RuntimeError, match="inplace"):
        y.sum().backward()


def test_t70_reject_broadcast_template_before_binding():
    torch = pytest.importorskip("torch")
    from pennylane_pauliprop.torch import differentiable_shared

    dev = qml.device("pauliprop.cpu", wires=1)
    tape = qml.tape.QuantumScript([qml.RY([0.1, 0.2], 0)], [qml.expval(qml.Z(0))])
    angles = torch.ones((2, 1), dtype=torch.float64)
    slots = torch.ones(1, dtype=torch.float64)
    with pytest.raises(ValueError, match="broadcast"):
        differentiable_shared(dev, tape, angles, slots)


def test_t70_retain_graph_and_rebind():
    torch = pytest.importorskip("torch")
    from pennylane_pauliprop.torch import differentiable_shared

    device = qml.device("pauliprop.cpu", wires=1, checkpoint_interval=1)
    tape = qml.tape.QuantumScript([qml.RY(0.0, 0)], [qml.expval(qml.X(0))])
    angles = torch.tensor([[0.1], [0.3]], dtype=torch.float64, requires_grad=True)
    slots = torch.tensor([0.2], dtype=torch.float64, requires_grad=True)
    for _ in range(2):
        output = differentiable_shared(device, tape, angles, slots)
        torch.testing.assert_close(output, torch.sin(angles + slots))
        for retain, scale in [(True, 1.0), (False, -0.4)]:
            dx, dw = torch.autograd.grad(output.sum() * scale, (angles, slots), retain_graph=retain)
            ref = scale * torch.cos(angles + slots)
            torch.testing.assert_close(dx, ref)
            torch.testing.assert_close(dw, ref.sum(0))
        with torch.no_grad():
            slots.add_(0.7)


def test_t70_external_alias_and_empty_slots():
    torch = pytest.importorskip("torch")
    from pennylane_pauliprop.torch import differentiable_shared

    dev = qml.device("pauliprop.cpu", wires=1)
    tape = qml.tape.QuantumScript([], [qml.expval(qml.X(0))])
    angles = torch.zeros((1, 1), dtype=torch.float64, requires_grad=True)
    slots = torch.empty(0, dtype=torch.float64, requires_grad=True)
    out = differentiable_shared(dev, tape, angles, slots)
    angles.detach().numpy()[:] = 1.0
    out.sum().backward()
    assert angles.grad.item() == 1
    assert slots.grad.shape == (0,)


def test_t70_fixed_channel_slots_and_mutation():
    torch = pytest.importorskip("torch")
    from pennylane_pauliprop import CorrelatedXXFlip
    from pennylane_pauliprop.torch import differentiable_shared

    dev = qml.device("pauliprop.cpu", wires=2, threads=2, checkpoint_interval=2)
    tape = qml.tape.QuantumScript(
        [qml.RY(0.0, 0), CorrelatedXXFlip(0.2, [0, 1]), qml.RX(0.0, 1), qml.GlobalPhase(0.0)],
        [qml.expval(qml.Z(0)), qml.expval(qml.Z(1))],
        trainable_params=[0, 2, 3],
    )
    x = torch.tensor([[0.2, 0.3], [-0.4, 0.15]], dtype=torch.float64, requires_grad=True)
    w = torch.tensor([0.1, 0.0, -0.23, 0.0, 0.6], dtype=torch.float64, requires_grad=True)
    y = differentiable_shared(dev, tape, x, w[::2])
    ref = 0.6 * torch.stack([(x[:, 0] + w[0]).cos(), x[:, 1].cos() * w[2].cos()], dim=1)
    torch.testing.assert_close(y, ref)
    tape.operations[1] = CorrelatedXXFlip(0.5, [0, 1])
    tape.measurements[0] = qml.expval(qml.X(0))
    tape.trainable_params = []
    g = torch.tensor([[1.0, -0.3], [0.2, 0.8]], dtype=torch.float64).T
    for actual, expected in zip(
        torch.autograd.grad(y, (x, w), g), torch.autograd.grad(ref, (x, w), g), strict=True
    ):
        torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-12)


def test_t70_inplace_angles_and_frozen_inference():
    torch = pytest.importorskip("torch")
    from pennylane_pauliprop.torch import differentiable_shared

    dev = qml.device("pauliprop.cpu", wires=1)
    tape = qml.tape.QuantumScript([qml.RY(0.1, 0)], [qml.expval(qml.Z(0))])
    angles = torch.ones((1, 1), dtype=torch.float64)
    slots = torch.ones(1, dtype=torch.float64)
    assert not differentiable_shared(dev, tape, angles, slots).requires_grad
    for bad in (slots.reshape(1, 1), slots * float("nan")):
        with pytest.raises(ValueError):
            differentiable_shared(dev, tape, angles, bad)
    y = differentiable_shared(dev, tape, angles.requires_grad_(), slots)
    with torch.no_grad():
        angles.add_(0.1)
    with pytest.raises(RuntimeError, match="inplace"):
        y.sum().backward()
