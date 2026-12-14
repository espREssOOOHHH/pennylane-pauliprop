"""One private frozen CH-SIMS batch. Run each mode in its own process."""

import argparse
import cProfile
import hashlib
import inspect
import json
import platform
import random
import resource
import statistics
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pennylane as qml
import torch
from pennylane_pauliprop import _core
from q4multi.model import Model
from q4multi.train import train_step

parser = argparse.ArgumentParser()
parser.add_argument("directory", type=Path)
parser.add_argument("mode", choices=["shift", "joint"])
parser.add_argument("--batch", type=int, default=32)
parser.add_argument("--threads", type=int, default=1)
parser.add_argument("--interval", type=int)
parser.add_argument("--profile", action="store_true")
args = parser.parse_args()
torch.set_num_threads(1)
raw, means, stds = torch.load(args.directory / "batch.pt", weights_only=True)
inputs, lengths, *labels = raw
batch = (
    [x[: args.batch] for x in inputs],
    [x[: args.batch] for x in lengths],
    *(x[: args.batch] for x in labels),
)
torch.manual_seed(42)
model = Model("butterfly_a", "pauliprop.shared").double()
layer = model.head.TensorHead.tensor_layer
dev = layer.device
dev.threads = args.threads
dev.checkpoint_interval = args.interval
if args.mode == "joint":
    from pennylane_pauliprop.torch import differentiable_shared

    template = qml.tape.make_qscript(layer.suffix)(layer.weights.detach().numpy())

    def joint(angles):
        return differentiable_shared(dev, template, angles, layer.weights.flatten(), hadamard=True)

    layer.forward = joint


def capture(module, args, out):
    global angles, values
    angles = args[0]
    angles.retain_grad()
    values = out
    out.retain_grad()


layer.register_forward_hook(capture)
initial = {k: v.clone() for k, v in model.state_dict().items()}
samples = []


def flat(tensors):
    return torch.cat([x.detach().flatten() for x in tensors]).numpy()


for i in range(9):
    model.load_state_dict(initial)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    torch.manual_seed(61)
    random.seed(61)
    np.random.seed(61)
    with qml.Tracker(dev) as tracker:
        start = time.perf_counter()
        loss = train_step(model, optimizer, batch, means, stds)["loss"].item()
        samples.append(time.perf_counter() - start)
    if i == 0:
        np.savez(
            args.directory / (args.mode + ".npz"),
            loss=loss,
            values=values.detach().numpy(),
            dx=angles.grad.numpy(),
            dw=layer.weights.grad.numpy(),
            grad=flat(p.grad for p in model.parameters() if p.grad is not None),
            updated=flat(model.parameters()),
        )
# Measure separate quantum paths on the last actual training inputs.
model.load_state_dict(initial)
suffix = qml.tape.make_qscript(layer.suffix)(layer.weights.detach().numpy())
x = angles.detach().numpy()
g = values.grad.numpy()


def forward():
    return dev.shared_forward(suffix, x, hadamard=True)


def weight():
    return dev.shared_vjp(suffix, x, g, hadamard=True)


def inputs_only():
    if args.mode == "joint":
        return dev.shared_input_vjp(suffix, x, g, hadamard=True)
    b, n = x.shape
    shifts = np.eye(n) * (np.pi / 2)
    shifted = x[:, None, :] + np.concatenate((shifts, -shifts))
    y = dev.shared_forward(suffix, shifted.reshape(-1, n), hadamard=True)
    pos, neg = np.split(y.reshape(b, 2 * n, -1), 2, axis=1)
    return np.einsum("bwm,bm->bw", (pos - neg) * 0.5, g)


def backward():
    if args.mode == "joint":
        return dev.shared_vjp(suffix, x, g, hadamard=True, return_input_grad=True)
    dw = weight()
    return inputs_only(), dw


def summary(times):
    median = statistics.median(times)
    return dict(raw=times, median=median, mad=statistics.median(abs(t - median) for t in times))


def bench(fn):
    times = []
    for _ in range(9):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    return summary(times[2:])


def digest(data):
    return hashlib.sha256(data).hexdigest()


metrics = {}
checks = {}
if args.mode == "joint":
    with np.load(args.directory / "shift.npz") as old, np.load(args.directory / "joint.npz") as new:
        for key in old:
            delta = new[key] - old[key]
            norm = np.linalg.norm(old[key])
            metrics[key] = [
                float(np.max(np.abs(delta))),
                float(np.linalg.norm(delta) / norm) if norm else None,
            ]
            if not np.isfinite(delta).all():
                raise ValueError(f"nonfinite {key}")
            np.testing.assert_allclose(new[key], old[key], atol=1e-10, rtol=1e-9, equal_nan=False)
            checks[key] = dict(
                shape=list(delta.shape),
                max_reference=float(np.max(np.abs(old[key]))),
                scaled=float(np.max(np.abs(delta) / (1e-10 + 1e-9 * np.abs(old[key])))),
                passed=True,
            )

print(
    json.dumps(
        dict(
            status="ok",
            schema=2,
            checks=checks,
            atol=1e-10,
            rtol=1e-9,
            native_version=_core.__version__,
            native_sha256=digest(Path(_core.__file__).read_bytes()),
            batch_sha256=digest((args.directory / "batch.pt").read_bytes()),
            model_sha256=digest(flat(initial.values()).tobytes()),
            slots_sha256=digest(layer.weights.detach().numpy().tobytes()),
            upstream_sha256=digest(g.tobytes()),
            train_sha256=digest(Path(inspect.getfile(train_step)).read_bytes()),
            script_sha256=digest(Path(__file__).read_bytes()),
            mode=args.mode,
            batch=args.batch,
            threads=args.threads,
            interval=args.interval,
            warmup=samples[:2],
            step=summary(samples[2:]),
            forward=bench(forward),
            input=bench(inputs_only),
            weight=bench(weight),
            backward=bench(backward),
            errors=metrics,
            hardware=platform.machine(),
            python=platform.python_version(),
            torch=torch.__version__,
            plugin=version("pennylane-pauliprop"),
            qml=qml.__version__,
            input_sha256=hashlib.sha256(x.tobytes()).hexdigest(),
            replay=tracker.history["recomputed_steps"],
            loss=loss,
            propagations=tracker.history["native_propagations"],
            pmr=tracker.history["peak_workspace_bytes"],
            rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        ),
        allow_nan=False,
    )
)

if args.profile:
    model.load_state_dict(initial)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    torch.manual_seed(61)
    random.seed(61)
    np.random.seed(61)
    with cProfile.Profile() as profile:
        train_step(model, optimizer, batch, means, stds)
    profile.dump_stats(str(args.directory / (args.mode + ".prof")))
