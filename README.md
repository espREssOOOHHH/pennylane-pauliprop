# PennyLane PauliProp

English | [简体中文](README.zh-CN.md)

## Background

PennyLane PauliProp is a CPU simulator for analytic expectation values of quantum circuits. It brings sparse Pauli propagation, as implemented by [PauliPropagation.jl](https://github.com/SparqleSim/PauliPropagation.jl), to PennyLane through the `pauliprop.cpu` device. The C++ core runs independently of Python and Julia.

The method represents the observable as a weighted sum of Pauli words and walks the circuit backwards in the Heisenberg picture. Each gate updates the Pauli words by conjugation. Equal terms are combined before optional truncation. For computational-basis inputs, terms containing X or Y contribute zero and Z factors determine the sign of the remaining terms. The cost depends on the number of terms generated and retained during propagation.

```mermaid
flowchart LR
    A["Circuit and Pauli observable"] --> B["Visit gates in reverse order"]
    B --> C["Conjugate Pauli terms"]
    C --> D["Combine equal terms"]
    D --> E["Optionally truncate"]
    E -->|More gates| B
    E -->|Final sum| F["Evaluate against the input basis state"]
```

## Installation

Install from [PyPI](https://pypi.org/project/pennylane-pauliprop/0.0.4/) using standard CPython 3.12–3.14.
Official wheels support Linux and WSL2 x86_64 (glibc 2.28+) and macOS 15+ arm64.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --only-binary=:all: --index-url https://pypi.org/simple/ pennylane-pauliprop==0.0.4
```

You can also download the matching wheel from the [v0.0.4 GitHub Release](https://github.com/espREssOOOHHH/pennylane-pauliprop/releases/tag/v0.0.4)
and install it in the same virtual environment. For example, on macOS 15+
with Apple Silicon and CPython 3.13:

```sh
python -m pip install ./pennylane_pauliprop-0.0.4-cp313-cp313-macosx_15_0_arm64.whl
```

Julia is unnecessary at runtime. The [installation guide](docs/2026-12-09_installation.md#english)
covers wheel selection, integrity checks, building from source, and a first run.

## Python usage

The native-gradient example below requires v0.0.2. For v0.0.1, set `diff_method="parameter-shift"` in the decorator.

```python
import pennylane as qml

dev = qml.device("pauliprop.cpu", wires=["control", "target"])

@qml.qnode(dev, diff_method="device")
def circuit(theta):
    qml.RY(theta, wires="control")
    qml.CNOT(wires=["control", "target"])
    return qml.expval(qml.Z("target"))

angle = qml.numpy.array(0.4, requires_grad=True)
print(circuit(angle))            # 0.921060994...
print(qml.grad(circuit)(angle))  # -0.389418342...
```

- **Analytic expectation values.** Supports the zero state and initial `BasisState`, real Pauli sums, multiple measurements, and forward parameter broadcasting.
- **Gate support.** Includes Clifford gates and native Pauli rotations such as `PauliRot`, `MultiRZ`, and `IsingXX/YY/ZZ`. Supported composite gates are decomposed into the native set.
- **Exact and truncated modes.** Exact propagation is the default. Set `min_abs_coeff` or `max_weight` to enable truncation. PennyLane's tracker exposes per-measurement propagation statistics.
- **First derivatives.** In lossless mode, `diff_method="device"` or `"best"` provides native Jacobians, JVPs, and VJPs, including broadcasted parameters. PennyLane parameter-shift and finite differences are also available. With truncation enabled, use `diff_method="device"` and `gradient_semantics="local_truncated"` to differentiate the selected branch, or `"approximate_rewind"` for estimated Jacobians and VJPs. Finite differences with truncation require `allow_approximate_finite_diff=True`.

For non-JIT JAX with Rewind, keep `device_vjp=False` so PennyLane can multiply the estimated Jacobian. Set propagation and gradient limits on the device constructor. Exceeding a resource limit raises `pennylane_pauliprop.ResourceLimitError`, a `RuntimeError` subclass, with the original message prefix followed by gate/tape locations and resource counters. Ordinary forward and differentiation calls report `peak_workspace_bytes=unavailable` when neither a workspace cap nor statistics tracking is active; shared entry points always account for their workspace.

Select the sorted forward backend with `storage="sorted"` and enable parallel execution with `threads=4`. Use `max_workspace_bytes` to limit native scratch per tape. The read-only native gate and wire representation counts as input storage. PennyLane Tracker reports its peak as `peak_workspace_bytes`. Leave headroom for parallel allocation overlap when setting the cap. The defaults are Hash and one thread.

| Limit | Current scope |
| --- | --- |
| Devices and states | CPU, up to 512 wires, zero state and computational `BasisState` |
| Measurements | Analytic Pauli expectation values, computational-basis probabilities, and Pauli-sum variance; finite shots, samples, counts, state and density matrices are unsupported |
| Circuits | Supported gates and decompositions; mid-circuit measurements, arbitrary state preparation, and general noise are unsupported |
| Differentiation | First order; Rewind JVP, higher derivatives, and JAX JIT are unsupported |

The M7 development branch supports `qml.DepolarizingChannel(p, wires=wire)`
and `qml.AmplitudeDamping(p, wires=wire)` in analytic circuits. Use a fixed real
scalar probability in `[0, 1]`. Native Exact and LocalTruncated gradients differentiate
rotation parameters in these circuits. Channel probabilities cannot be trained,
and ApproximateRewind is unavailable for circuits containing a channel.
PennyLane's QNode and `qml.execute` check the trainable slots of every original
tape before differentiation. Direct `Device.execute` evaluates forward values.

Version 0.0.4 adds `qml.BitFlip(p, wires=wire)`,
`qml.PhaseFlip(p, wires=wire)`, and `qml.PhaseDamping(p, wires=wire)`
with the same fixed-probability and rotation-gradient rules.

The M11 development branch adds `CorrelatedXXFlip` from
`pennylane_pauliprop`. Call `CorrelatedXXFlip(0.25, wires=[0, 1])` inside a
QNode to apply XX jointly with fixed probability 0.25. It preserves ZZ parity
and can change the Z expectation on each wire. Native rotation gradients and
checkpoint replay support this channel. See the [M11 ADR](docs/adr/2026-12-12_m11-correlated-xx-noise.md).

The M8 development branch supports lossless `qml.probs(wires=[...])` on up to
eight measured wires per result. The first requested wire is the most significant
bit of the probability index. Use `diff_method="device"` for native first-order
Jacobian, JVP and VJP, or use PennyLane parameter-shift or finite differences.
For lossless `qml.var(observable)` with up to 16 fixed real Pauli terms, use
`diff_method=None`.

See the [VQE example](examples/vqe.py) for a parameter-shift optimization.

The M10 development branch supports `checkpoint_interval=16` for Exact and
LocalTruncated Cached Reverse gradients. It saves segment boundaries and
replays each segment during the reverse sweep. The default uses the full trace.
For example, use `qml.device("pauliprop.cpu", wires=32, checkpoint_interval=16)`
with `diff_method="device"`. The tracker sums replayed gates across native
observables in `recomputed_steps`. JVP uses Forward AD. Parameter-shift and
finite differences use forward propagation. Checkpointing requires Cached
Reverse and rejects Approximate Rewind. An interval of 1 or a single segment
can increase workspace use. Budget failures raise an exception.

### Experimental shared training (source checkout only)

Shared VJP rejects nonzero cotangent magnitude ratios above 2^40. The development build keeps a separate exponent for shared reverse weights. Individual gradient contributions round to FP64, including subnormals and zero. Overflow still raises OverflowError. Ill-conditioned cancellation can still lose precision.

Use one Exact hash suffix and fixed RY inputs in device wire order. Set
`hadamard=True` on both calls for H before each RY. Forward returns a NumPy
batch of expectations. VJP sums weighted contributions per trainable tape
slot. Apply the classical chain rule for tied slots. The example differentiates
the batch mean. For a single tape, `product_prefix=N` folds the first N
non-trainable H/RY gates after an optional BasisState into the input state.

```python
import pennylane as qml

dev = qml.device("pauliprop.cpu", wires=1)
suffix = qml.tape.QuantumScript([qml.RY(0.3, 0)], [qml.expval(qml.Z(0))], trainable_params=[0])
angles = [[0.1], [0.2]]
values = dev.shared_forward(suffix, angles)
gradient = dev.shared_vjp(suffix, angles, [[0.5], [0.5]])
```

### Input derivatives and PyTorch (M12 development build)

Continue the example above. Input gradients keep shape [batch, wires]. Joint
VJP returns these gradients and the summed physical slot gradients in one sweep
per expectation. Numeric calls take fixed arrays. For first-order autograd,
install Torch separately and pass CPU float64 tensors. Construct tied slots
with Torch operations in template trainable parameter order. Use numeric
placeholders in an unbroadcast native suffix. Ordinary QNode broadcasting
still expands into independent tapes. The bridge snapshots angle values and the bound
template for backward. Avoid in-place changes to saved tensors. The cotangent
range check cannot bound relative error under severe cancellation.

```python
dx = dev.shared_input_vjp(suffix, angles, [[0.5], [0.5]])
dx, dw = dev.shared_vjp(suffix, angles, [[0.5], [0.5]], return_input_grad=True)

import torch
from pennylane_pauliprop.torch import differentiable_shared

x = torch.tensor(angles, dtype=torch.float64, requires_grad=True)
w = torch.tensor([0.3], dtype=torch.float64, requires_grad=True)
y = differentiable_shared(dev, suffix, x, w)
y.mean().backward()
```

## Software stack and references

- C++20 core, CMake and nanobind for the Python extension, and scikit-build-core for packaging.
- PennyLane 0.45.x and NumPy 2 for the Python device, with Catch2 and pytest for regression tests.
- The project source uses [Apache-2.0](LICENSE). The [NOTICE](NOTICE) records bundled components and the provenance of Julia reference data.
- PauliPropagation.jl v0.9.2 is the pinned numerical reference. See the [Julia fixture guide](reference/julia/README.md), [software design specification](docs/SDS.md), and [benchmark guide](benchmarks/README.md).
