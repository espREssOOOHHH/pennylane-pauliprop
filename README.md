# PennyLane PauliProp

简体中文 · [English](#english)

## 项目背景

PennyLane PauliProp 是一个在 CPU 上计算量子电路解析期望值的模拟器。项目参考 [PauliPropagation.jl](https://github.com/SparqleSim/PauliPropagation.jl) 的稀疏 Pauli 传播方法，通过 `pauliprop.cpu` 设备接入 PennyLane。C++ 核心可独立于 Python 和 Julia 运行。

该方法把观测量表示为带权 Pauli 词之和，并在 Heisenberg 绘景中逆序遍历电路。每一步用门的共轭作用更新 Pauli 词，归并相同项，再按需截断。对于计算基初态，含 X 或 Y 的项贡献为零，其余项的符号由 Z 因子与初态共同决定。计算开销取决于传播过程中生成和保留的项数。

```mermaid
flowchart LR
    A["电路与 Pauli 观测量"] --> B["逆序遍历电路门"]
    B --> C["共轭更新 Pauli 项"]
    C --> D["归并相同项"]
    D --> E["按需截断"]
    E -->|还有门| B
    E -->|传播完成| F["在计算基初态上取期望"]
```

## 安装

使用标准 CPython 3.12–3.14 从 [正式 PyPI](https://pypi.org/project/pennylane-pauliprop/0.0.8/) 安装。
官方 wheel 支持 Linux 和 WSL2 x86_64（glibc 2.28+）及 macOS 15+ arm64。

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --only-binary=:all: --index-url https://pypi.org/simple/ pennylane-pauliprop==0.0.8
```

也可以从 [v0.0.8 的 GitHub Release](https://github.com/espREssOOOHHH/pennylane-pauliprop/releases/tag/v0.0.8) 下载匹配的 wheel，
在同一虚拟环境中安装。以下以 macOS 15+、Apple Silicon 和 CPython 3.13 为例。

```sh
python -m pip install ./pennylane_pauliprop-0.0.8-cp313-cp313-macosx_15_0_arm64.whl
```

设备运行无需 Julia。[安装教程](docs/2026-12-09_installation.md)包含选包、校验、源码构建及首次运行步骤。

## Python 用法

下面的原生梯度示例需要 v0.0.2。使用 v0.0.1 时，将装饰器中的选项改为 `diff_method="parameter-shift"`。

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

- **解析期望值。** 支持全零初态、初始 `BasisState`、实系数 Pauli 和、多测量和前向参数广播。
- **门支持。** 支持 Clifford 门以及 `PauliRot`、`MultiRZ`、`IsingXX/YY/ZZ` 等原生 Pauli 旋转。支持的复合门会分解为原生门。
- **精确与截断模式。** 默认精确传播。设置 `min_abs_coeff` 或 `max_weight` 可开启截断。通过 PennyLane 的 tracker 可查看每项测量的传播统计。
- **一阶导数。** 无损模式的 `diff_method="device"` 和 `"best"` 提供原生 Jacobian、JVP、VJP，支持广播参数。无损模式也支持 PennyLane 的 parameter-shift 与有限差分。开启截断后，使用 `diff_method="device"` 并显式设置 `gradient_semantics="local_truncated"` 可求当前保留分支的导数。 `"approximate_rewind"` 提供估计 Jacobian 和 VJP。有损有限差分需设置 `allow_approximate_finite_diff=True`。

非 JIT 的 JAX 可以对 Rewind 返回的估计 Jacobian 做框架内乘积，请保持 `device_vjp=False`。传播和梯度资源限制通过设备构造参数设置。超过资源上限会抛出 `pennylane_pauliprop.ResourceLimitError`（`RuntimeError` 子类），消息保留原前缀并追加门/tape 位置与资源统计；普通前向与微分入口在未设置工作区上限且未启用统计时报告 `peak_workspace_bytes=unavailable`，shared 入口保持原有工作区计数。

设置 `storage="sorted"` 可选用有序向量前向后端，设置 `threads=4` 可并行执行 tape、测量或大型前向候选块。默认为 Hash 和单线程。用 `max_workspace_bytes` 限制每条 tape 的原生工作区。原生只读门和 wire 表示按输入存储计量。Tracker 的 `peak_workspace_bytes` 提供实测峰值。设置预算时应给并行分配重叠留出余量。

| 限制 | 当前范围 |
| --- | --- |
| 设备与初态 | CPU、最多 512 wires，支持全零初态和计算基 `BasisState` |
| 测量 | 解析 Pauli 期望值、计算基概率和 Pauli 和方差；暂不支持有限 shots、samples、counts、态矢量及密度矩阵 |
| 电路 | 支持列出的门及分解；暂不支持中途测量、任意初态准备及通用噪声 |
| 微分 | 一阶梯度；暂不支持 Rewind JVP、高阶微分和 JAX JIT |

v0.0.2 在解析电路中支持 `qml.DepolarizingChannel(p, wires=wire)`
和 `qml.AmplitudeDamping(p, wires=wire)`。概率须为 `[0, 1]` 内的固定实标量。
原生 Exact 和 LocalTruncated 可对这类电路的旋转参数求导。通道概率不可训练，
含通道的电路不支持 ApproximateRewind。
PennyLane 的 QNode 和 `qml.execute` 在求导前检查每条原始 tape 的可训练槽位。
直接调用 `Device.execute` 只计算前向值。

v0.0.4 新增 `qml.BitFlip`、`qml.PhaseFlip` 和 `qml.PhaseDamping`，
沿用固定概率和旋转参数的一阶求导规则。

v0.0.2 支持无损 `qml.probs(wires=[...])`，每项结果最多测量 8 个 wire。
概率索引的最高位对应请求中的第一个 wire。原生一阶 Jacobian、JVP 和 VJP
使用 `diff_method="device"`，也可用 PennyLane 的 parameter-shift 或有限差分。
对最多含 16 项固定实系数 Pauli 和的无损 `qml.var(observable)`，
请用 `diff_method=None`。

v0.0.5 提供 `pennylane_pauliprop.CorrelatedXXFlip`。
在 QNode 中调用 `CorrelatedXXFlip(0.25, wires=[0, 1])`，以固定概率
0.25 同时对两条 wire 施加 X。该通道保留 ZZ 奇偶校验，可改变单线 Z
期望值，支持原生旋转参数梯度和 checkpoint 重放。
见 [M11 ADR](docs/adr/2026-12-12_m11-correlated-xx-noise.md)。

可运行 [VQE 示例](examples/vqe.py) 查看如何使用 parameter-shift 优化电路。

v0.0.5 的 Exact 和 LocalTruncated Cached Reverse 梯度可设置
`checkpoint_interval=16`，保存段边界并在反向逐段重放。默认保存完整 trace。
例如，使用 `qml.device("pauliprop.cpu", wires=32, checkpoint_interval=16)`
并在 QNode 中指定 `diff_method="device"`。Tracker 的 `recomputed_steps`
汇总每个 native observable 的重算门数。JVP 使用 Forward AD。
parameter-shift 和有限差分沿用前向传播。启用 checkpoint 必须使用 Cached Reverse，
与 Approximate Rewind 互斥。间隔为 1 或形成单段时，工作区可能增大。
超过预算会抛出异常。

### 共享训练实验接口（v0.0.7）

共享 VJP 拒绝非零权重绝对值之比超过 2^40 的请求。开发版为共享反向权重单独保存指数。最终梯度贡献按 FP64 舍入，可得到次正规数或零。溢出仍抛出 OverflowError。严重相消仍可能损失精度。

使用一条 Exact、Hash 后缀，按设备线序传入固定 RY 角度。若每线先施加 H，
两次调用都传入 `hadamard=True`。前向返回 NumPy 期望矩阵，VJP 按训练槽位
返回批量加权和。重复使用同一变量时需自行应用链式法则。下面计算批均值的梯度。
单 tape 可用 `product_prefix=N` 折叠可选 BasisState 后的 N 个非训练 H/RY 门。

```python
import pennylane as qml

dev = qml.device("pauliprop.cpu", wires=1)
suffix = qml.tape.QuantumScript([qml.RY(0.3, 0)], [qml.expval(qml.Z(0))], trainable_params=[0])
angles = [[0.1], [0.2]]
values = dev.shared_forward(suffix, angles)
gradient = dev.shared_vjp(suffix, angles, [[0.5], [0.5]])
```

### 输入梯度与 PyTorch（实验接口）

接上例，输入梯度保留 [样本数, 线数] 形状。联合 VJP 每个测量只做一次初始传播，
同时返回输入梯度与按样本求和的物理槽位梯度。数值接口接收固定数组。
一阶自动微分需单独安装 Torch，使用 CPU float64 张量。原生后缀模板使用数值占位，
不允许广播。重复或缩放参数请在 Torch 图内按模板训练槽位顺序构造。
普通 QNode 广播仍展开为独立 tape。桥接保存输入角和绑定模板的快照。请勿原地修改已保存的张量。
上游权重跨度检查无法保证严重相消时的相对精度。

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

## 软件栈与参考资料

- C++20 核心，使用 CMake 和 nanobind 构建 Python 扩展，使用 scikit-build-core 打包。
- Python 设备使用 PennyLane 0.45.x 和 NumPy 2，回归测试使用 Catch2 和 pytest。
- 项目源码采用 [Apache-2.0](LICENSE)。[NOTICE](NOTICE) 记录 wheel 捆绑的组件及 Julia 对照数据来源。
- 固定使用 PauliPropagation.jl v0.9.2 作数值参考。参见 [Julia 对照数据指南](reference/julia/README.md)、[软件设计规格](docs/SDS.md) 和 [基准测试指南](benchmarks/README.md)。

## English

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

Install from [PyPI](https://pypi.org/project/pennylane-pauliprop/0.0.8/) using standard CPython 3.12–3.14.
Official wheels support Linux and WSL2 x86_64 (glibc 2.28+) and macOS 15+ arm64.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --only-binary=:all: --index-url https://pypi.org/simple/ pennylane-pauliprop==0.0.8
```

You can also download the matching wheel from the [v0.0.8 GitHub Release](https://github.com/espREssOOOHHH/pennylane-pauliprop/releases/tag/v0.0.8)
and install it in the same virtual environment. For example, on macOS 15+
with Apple Silicon and CPython 3.13:

```sh
python -m pip install ./pennylane_pauliprop-0.0.8-cp313-cp313-macosx_15_0_arm64.whl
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

v0.0.2 supports `qml.DepolarizingChannel(p, wires=wire)`
and `qml.AmplitudeDamping(p, wires=wire)` in analytic circuits. Use a fixed real
scalar probability in `[0, 1]`. Native Exact and LocalTruncated gradients differentiate
rotation parameters in these circuits. Channel probabilities cannot be trained,
and ApproximateRewind is unavailable for circuits containing a channel.
PennyLane's QNode and `qml.execute` check the trainable slots of every original
tape before differentiation. Direct `Device.execute` evaluates forward values.

v0.0.4 adds `qml.BitFlip`, `qml.PhaseFlip`, and `qml.PhaseDamping` under the
same fixed-probability and first-order rotation derivative rules.

v0.0.2 supports lossless `qml.probs(wires=[...])` on up to
eight measured wires per result. The first requested wire is the most significant
bit of the probability index. Use `diff_method="device"` for native first-order
Jacobian, JVP and VJP, or use PennyLane parameter-shift or finite differences.
For lossless `qml.var(observable)` with up to 16 fixed real Pauli terms, use
`diff_method=None`.

Version 0.0.5 adds `CorrelatedXXFlip` from
`pennylane_pauliprop`. Call `CorrelatedXXFlip(0.25, wires=[0, 1])` inside a
QNode to apply XX jointly with fixed probability 0.25. It preserves ZZ parity
and can change the Z expectation on each wire. Native rotation gradients and
checkpoint replay support this channel. See the [M11 ADR](docs/adr/2026-12-12_m11-correlated-xx-noise.md).

See the [VQE example](examples/vqe.py) for a parameter-shift optimization.

Version 0.0.5 supports `checkpoint_interval=16` for Exact and
LocalTruncated Cached Reverse gradients. It saves segment boundaries and
replays each segment during the reverse sweep. The default uses the full trace.
For example, use `qml.device("pauliprop.cpu", wires=32, checkpoint_interval=16)`
with `diff_method="device"`. The tracker sums replayed gates across native
observables in `recomputed_steps`. JVP uses Forward AD. Parameter-shift and
finite differences use forward propagation. Checkpointing requires Cached
Reverse and rejects Approximate Rewind. An interval of 1 or a single segment
can increase workspace use. Budget failures raise an exception.

### Experimental shared training (v0.0.7)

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

### Input derivatives and PyTorch (experimental)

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
