"""Optional first-order PyTorch interface for shared exact expectations."""

from copy import copy, deepcopy

import pennylane as qml
import torch
from torch.autograd.function import once_differentiable


class _Shared(torch.autograd.Function):
    @staticmethod
    def forward(ctx, angles, slots, device, suffix, hadamard):
        # Keep version checks on both originals. NumPy aliases can bypass
        # those checks, so use the same owned values for both sweeps.
        snapshot = angles.detach().clone()
        ctx.save_for_backward(angles, slots, snapshot)
        ctx.hadamard = hadamard
        ctx.device = copy(device)
        bound = suffix.bind_new_parameters(slots.detach().tolist(), suffix.trainable_params)
        ctx.tape = deepcopy(bound)
        values = ctx.device.shared_forward(ctx.tape, snapshot.numpy(), hadamard=hadamard)
        return torch.from_numpy(values)

    @staticmethod
    @once_differentiable
    def backward(ctx, upstream):
        _, _, angles = ctx.saved_tensors
        args = (ctx.tape, angles.detach().numpy(), upstream.detach().resolve_neg().numpy())
        need_dx, need_dw = ctx.needs_input_grad[:2]
        dx = dw = None
        if need_dw:
            result = ctx.device.shared_vjp(*args, hadamard=ctx.hadamard, return_input_grad=need_dx)
            if need_dx:
                dx, dw = result
            else:
                dw = result
        elif need_dx:
            dx = ctx.device.shared_input_vjp(*args, hadamard=ctx.hadamard)
        return (
            None if dx is None else torch.from_numpy(dx),
            None if dw is None else torch.from_numpy(dw),
            None,
            None,
            None,
        )


def differentiable_shared(device, suffix_template, angles, slots, *, hadamard=False):
    """Bind one CPU float64 tensor per input matrix and flat physical slot vector.

    Construct tied slots in Torch before calling this function. The template must
    have native gates and explicitly selected trainable parameters.
    """
    for tensor in (angles, slots):
        if (
            not isinstance(tensor, torch.Tensor)
            or tensor.device.type != "cpu"
            or tensor.dtype != torch.float64
            or tensor.layout != torch.strided
        ):
            raise ValueError("Expected strided CPU float64 tensors")
    # Rebinding scalar slots can otherwise erase evidence of a broadcast.
    if (
        not isinstance(suffix_template, qml.tape.QuantumScript)
        or suffix_template.batch_size is not None
    ):
        raise ValueError("Expected one non-broadcast suffix template")
    if any(qml.math.requires_grad(p) for p in suffix_template.get_parameters(trainable_only=False)):
        raise ValueError("Use numeric template parameters and pass trainable values via slots")
    if slots.shape != (len(suffix_template.trainable_params),):
        raise ValueError("Expected one value per trainable suffix slot")
    if not torch.isfinite(slots).all():
        raise ValueError("Expected finite slots")
    return _Shared.apply(angles.resolve_neg(), slots, device, suffix_template, hadamard)
