# ADR：M13 共享计算上下文复用与结构化传播预研

- 日期：2026-12-14
- 状态：提议（待维护者批准与 M13-0 性能门禁；不是已实现功能）
- 前置：M12 显式 Native Input VJP / Joint VJP / Torch bridge 的整改及合并门禁；未关闭的 M12 性能验收继续追踪
- 建议路径：`docs/adr/2026-12-14_m13-shared-execution-reuse.md`
- 受众：PauliProp 下游开发 Agent、维护者和性能验收人员

## 1. 背景与证据等级

### 1.1 用户反馈（尚未独立复跑）

使用 v0.0.6 + Shared Batch Parameter Shift 的 32Q 负载：

| 指标 | B=32 | B=96 |
|---|---:|---:|
| Weight VJP | 421 ms | 436 ms |
| Input angle gradient（旧 Shift） | 881 ms | 2,327 ms |
| 两项独立计时之和（仅用于估计） | 1,302 ms | 2,763 ms |
| 输入梯度占两项之和 | 67.7% | 84.2% |

用户另报告 16Q 峰值 Pauli 项为 135，32Q 为 18,225（恰为 135²）。这只是结构化传播的线索：尚无逐门项数、算符因子、门序及相同口径的完整记录，不能证明 32Q 展开确为两个独立的 135 项子树。32Q 完整训练尚未启动；16Q 当前训练队列和未来第五层实验是应用研究计划，不是本 ADR 的框架实现要求。

### 1.2 本次实际核对的源码与历史证据

读取附件 `PauliProp_M12_ffaeec5_20261214.zip` 中 `docs/SDS.md`、`docs/adr/2026-12-13_m12-native-input-vjp.md`、`cpp/bindings.cpp`、`cpp/include/pauliprop/differentiation/gradient.hpp`、`python/pennylane_pauliprop/torch.py`、`benchmarks/m12/step.py` 和 `CONTEXT.md`。该附件是 ffaeec5 基线上的 M12 未提交工作区，不等于最新正式版本。未访问远端、未运行 32Q 训练、未修改生产代码。

实际 M12 已有：`shared_input_vjp`、`shared_vjp(..., return_input_grad=True)`、`differentiable_shared`（CPU FP64 一阶）。`compute_shared` 中无权重的 forward 使用 `propagate_sum`，其终端 snapshot 不持久化；joint 使用 `cached_reverse` 的 terminal 回调收缩 dx，再以完整 support 初始化 dw dual。`_Shared.forward` 保存 tensors、绑定后的 tape 与浅复制 Device 配置，`_Shared.backward` 重新进入 native 调用。现行 SDS 明确不要求跨调用缓存，M13 若启用必须通过新 ADR 修订该约定。

M12 已有 16Q 实测记录及审计显示，B32 quantum joint backward 相比旧 Shift+weight 路径约 1.83–4.09×，完整 step 约 0.991–1.045×（历史审计复核值）；独立量子分项计时仅约整步 0.4%，并非严格同一 step 的 profiler 分解。M12 T72 未达全部目标，远端 T73 在该快照仍待验。32Q 可能具有完全不同的占比，不能直接沿用 16Q 的结论或宣称新优化已达到收益。

## 2. 决策及范围

| 反馈 | 决策 | 理由 |
|---|---|---|
| 原生输入角 VJP | P0：使用现成 M12 能力完成 32Q 验证；必要时针对实测热点修复 | 已有实现，直接命中当前主要梯度成本；不再重复立项输入 VJP |
| Forward / Backward 计算上下文 | P1：仅在 M13-0 预登记收益门槛成立后实施 M13a/b | 可消除一次 initial sweep，但需要支付 forward 建 trace、跨调用内存、生命周期和并发成本 |
| Factorized Pauli Propagation | P2：仅做独立、限时 PoC，生产实现另立 ADR | 可能缓解乘积展开，但仅在严格结构条件下成立；跨分区门和共享槽位的导数复杂 |

MUST：先完成 M12 相关数值、资源、Torch、基准工具和远端合并门禁；不得将 T71 自动 broadcast 或 T72 完整训练性能未完成的状态默认为通过。M13-0 的 profiling 可与整改并行，但不以不稳定开发快照作为正式性能比较基线。

非目标：通用 broadcast fast path、任意纠缠输入、data re-uploading、LocalTruncated/Rewind 共享上下文、FP32、GPU、sharding、跨 optimizer step 缓存、跨 observable 合并、任意张量网络模拟器、为某个 Butterfly 模型硬编码门结构。M13 不改变默认 Shared API 行为及 FP64 Exact 数值契约。

## 3. M13-0：32Q 原生 VJP 验证与热点归因（必做）

### 3.1 使用已实现的 M12，而非重复开发

对真实 32Q 电路，固定样本、共享参数、测量、loss reduction 及物理 slot 映射，比较：

- A：正式 v0.0.6 + 用户原有批量 Shift + Shared Weight VJP（历史功能基线）。
- B：同一 M12 Release wheel 的 input-only + weight-only，分别调用（归因用）。
- C：同一 M12 Release wheel 的 joint VJP（M13 性能基线）。
- D：真实 `differentiable_shared` 桥接训练 step（前向与反向分别测量，同时记录整步嵌套 profiler）。
- E：只有 M13a/b 立项后才增加的 context 路径；与 C/D 比较，不与 A 混算 M13 新增收益。

示例（以最新 API 实际签名为准）：

```python
# 已有 M12，不是新增 M13 API
from pennylane_pauliprop.torch import differentiable_shared
values = differentiable_shared(dev, suffix_template, angles, slots, hadamard=True)
# 普通 PyTorch loss.backward() 应自动获得 dx 与 dw
```

`slots` 在 PyTorch 计算图内构造；保留共享、缩放、取负及复合参数经典链式法则。普通 NumPy 数值 API 不因新增 context 而自动可微。不能通过 detach 经典编码器绕开输入梯度。

32Q 旧输入角梯度占两个独立梯度分项之和的约 68%/84%；如果其速度单独提高 5×，且权重梯度耗时不变，两个分项之和理论上约加速 2.18×/3.06×。这只是估算，不是 joint 或整步实测。联合路径还可能消除独立的 initial sweep，需实际测量。

### 3.2 必测性能分项

每个 observable 记录 initial sweep、structural support 更新、trace/checkpoint 保存、terminal primal 项数、终端 support 项数、input contraction、weight dual seed、reverse/replay、序列化/转换及线程调度时间。区分 `peak_terms` 与 terminal K；高峰项可能在中间门产生，不能用峰值直接估计输入收缩复杂度。

同时记录逐门词条、实际 Pauli weight 分布、每测量分布、B、N、M、P、active gates、native_propagations、recomputed_steps、PMR、RSS。诊断插桩与无插桩稳态计时分开；完整训练使用嵌套 profile 分解经典 encoder、融合层、量子 forward/backward、loss、optimizer，避免用不同调用的 median 相减作为精确时间归因。

最小矩阵：真实 16Q（回归）、32Q（主目标）；B=32、96，另有 B=1 小样本；线程 1/4（可先测 2），checkpoint=None 与真实适合间隔（例如 16，需实测）。两个受控平台各自同机 Release 配对。真实第五层全旋转/仅 Clifford 可作为额外 workload，但必须保持各自电路不变再比较新旧实现，禁止以改变模型的 expressivity 充当框架优化。

### 3.3 Context 立项门槛（候选，先登记再测）

估计旧一次训练量子层 `F+B` 成本中可避免的重复传播/trace 重建比例。仅当这一部分占比足够，且预算允许在 forward 与 backward 之间持有必要状态时，才开发 context PoC。

建议候选门槛：以 B32/B96 真实 32Q 中至少一个预登记代表负载，在相同线程/预算/数值条件下，context 相对 M12 独立 forward+joint backward **总量子层时间下降 ≥15%**（不是只计 backward），并报告另一个 batch 的回归结果。另一个 batch 建议不退化超过 5%（测量噪声需结合 MAD 判断），峰值实时 native PMR 建议不超过原路径 1.5× 且不超现行硬预算；可由 profiling 在编码前提出经批准的替代门槛。未达到即不进入生产实现。全 step 加速另外报告；不以 16Q 的 1.5× 目标强制 M13 内核达到不可能的整步比例。

## 4. M13a：可复用 Shared Context（条件立项）

### 4.1 比较缓存粒度，不默认缓存所有东西

| 方案 | 能节省的工作 | 代价/限制 |
|---|---|---|
| 当前 M12：无跨调用状态 | 无；forward 和 backward 各 M 次 initial sweep | 低保留内存，默认继续保留 |
| Terminal-only context | input-only backward 的传播；或已有终端收缩重复工作 | 只保存非零系数不能构造 weight VJP；joint 仍需 trace/support，不得宣传为联合反向免传播 |
| Training context + full trace | 可避免 joint backward 的 initial sweep 和 trace 重建 | forward 必须执行 support/trace 构建；跨测量保留状态可能显著提高峰值和生命周期内存 |
| Training context + checkpoint | 可避免 joint backward 的 initial sweep，按 M10 重放段内 trace | 保留各边界和终端状态，backward 仍重放；未必比 full trace 更快 |

首选 PoC 由 §3 的 profile 决定。如果真实用户同时需要 dx/dw，优先比较 training context 的 full trace 和 checkpoint 两种方案，terminal-only 仅作为 input-only 小切片或消融，不单独为它扩张公共 API。不要把 forward 当前的 `propagate_sum` 缓存称为可用的完整 weight trace。构建 training context 需调用现有 `ReverseState` / `build_reverse_trace`，保存完整 structural support；不可用非零 terminal primal 替代。

### 4.2 候选 API（显式 opt-in，不是现有签名）

```python
# 建议草图：具体返回类型、参数名须对照最新版接口评审
values, ctx = dev.shared_forward(
    suffix, angles, hadamard=True, return_context=True,
    # 可选明确梯度模式；默认现有路径不变
)
dx, dw = dev.shared_backward(ctx, cotangents)
```

现有 `shared_forward` 默认返回 values，`shared_vjp` 默认返回 dw，`return_input_grad=True` 返回 `(dx, dw)`，`shared_input_vjp` 返回 dx，全部保持兼容。建议 context 第一版仅对显式 joint 训练模式开放；若需支持 input-only/weight-only 或框架冻结分支，先定义模式并测试，不能隐式为无梯度 forward 构建昂贵 trace。显式 context 请求资源超限应报错，不捕获错误后悄悄改走无缓存或其他模拟器。普通无 context 调用仍走原路径。

### 4.3 传播与反向契约

设 M 是原生 expectation 数，B 是 batch size，L 是有效门数。

- 当前 M12：一次 forward 计 M initial sweeps；一次 joint backward 计 M initial sweeps（checkpoint replay 另计）。
- Context 目标：一次带梯度上下文的 forward 计 M initial sweeps，同时形成 weight 所需 trace/checkpoint；随后 backward 不再执行独立 initial sweep。Full trace 的 replay=0；checkpoint replay 仍按实际有效门数计，不能称为零传播成本。
- 每个 measurement 仍独立保存 terminal primal、结构 support、必要边界和逻辑统计。输入梯度使用 terminal primal；权重 seed 从完整 support 初始化。沿用 M12 缩放乘积、零因子和权重动态范围/相消契约。
- cotangent 直到 backward 才已知；forward 不能提前构建最终加权 dual。保留按样本、按测量的确定性归约；禁止跳过零 cotangent 的验证和统计语义，除非独立 ADR 修改。
- 不跨不同 observable 共享算符或合并测量。保持所有物理 slot、共享参数映射及框架返回形状。checkpoint 按有效门数，保留原始门索引、no-op/零概率门/零角度的既有语义。

### 4.4 内存和所有权（硬门禁）

当前 PMR scope 随一次调用结束而销毁，不能把其容器、span 或指针直接返回 Python。Context 必须拥有稳定地址、生命周期覆盖所有被保存对象的 native resource，析构顺序保证 resource 最后释放；context 本身 move-only/opaque，禁止隐式 allocator copy。不能通过转移到普通 heap 逃避 PMR。测量 worker 的临时状态及持久 trace 必须都计入。

必须考虑：原路径只需有序窗口内若干 measurement 的 trace，而 context 可能跨整个 M 保存它们；这可能由 O(window × trace) 变为 O(M × trace)。不能只用单 measurement 峰值推断 context 总成本。

- `max_workspace_bytes` 对一个 context 的所有 retained states 和当前 active scratch 的实时合计生效，包括 forward、空闲保留、backward replay/dual/worker buffers；同一 resource 或严格等价的统一账本，不得每测量重新获得完整额度。明确最终返回值/不可变输入的既有排除范围，不把缓存伪装成 output。
- `max_gradient_terms` 继续保持原有每 measurement 适用 trace/support 语义；若拟引入跨测量额外词条总限额，需独立命名并说明，不悄悄改变既有计量。PMR 始终覆盖所有测量的总实际字节。
- 记录 `retained_context_bytes`（forward 返回、无 active scratch 时保留的 native bytes），`peak_workspace_bytes`（含 retained 与 scratch 的真实高水位），区分 forward/backward phase 与 context lifetime peak，避免跨调用统计相加或漏计。
- 无跨 optimizer step 的全局 cache，无按 tape 内容 hash 的无界缓存。多个同时存活 context 的内存可累积；明确每-context 预算并在 RSS 基准中测量多个 outstanding graph，不能暗示是进程总上限。
- 不默认物化 B×K、B×M×K×N 特征/导数矩阵；继承 M12 输入 VJP 的稀疏扫描和工作区约束。

### 4.5 生命周期、重入和失败

Context 是某次 forward 的独立数值快照，固定 suffix/gates/参数/slots/observables/wire order/noise/angles/hadamard/options/precision；之后修改原始对象不改变已保存的值。不得接受新的 angles 或 suffix 混配。跨 Device 使用的规则需明确（建议 context 自持配置，其他 Device 拒绝）；验证 shape/finite/dynamic range 仍在 backward 执行。明确线程安全边界，不允许同一个 context 同时被两个 backward 消费；独立 context 并发应安全。GIL 释放前完成 Python 对象读取、转换和所有权建立；native workers 不调用 Python。异常先 join workers，按固定测量顺序报告，无部分输出。

建议显式 context 首版为一次成功 backward 后消费的 handle；状态为 ready → in-use → consumed，显式 close/析构释放，重复消费、已关闭、非法并发明确拒绝。非法 cotangent 在消费前失败且保留 ready；资源/worker 中途失败可使 context invalid 并释放全部状态，允许重新 forward 建立新 context，不能宣称损坏 context 可重试。若实现可重放/非破坏性上下文，必须证明重入与预算，并单独规定是否保留缓存。不得为复用而引入不受预算的 trace 深拷贝。

## 5. M13b：Torch 训练桥接（条件立项，依赖 M13a）

保持原 `differentiable_shared` 默认行为。可选新路径须保持 CPU FP64 一阶契约，保存数值快照与 Tensor version guard；经典图仍传入物理 slots，backward 返回 dx/dw，PyTorch 做外部链式法则。普通原地修改仍按版本规则拒绝，NumPy alias 不应改变 context 的独立数值快照。

**不可把单次消费 context 直接替代现有支持 retain_graph 的桥接。** 若采用破坏性 drain/replay，第一版可仅提供显式数值 context，不启用 Torch；或在 opt-in Torch 路径中明确首次 backward 消费后，后续合法 backward（retain_graph、多次 VJP）通过原有 M12 路径从不可变快照重新计算，并分别计数。这是显式文档化的生命周期策略，不是资源错误后的静默 fallback。若不能保持旧契约则不接入 Torch，生产采用原 M12 桥接。

冻结输入/权重、no_grad、空 slots 不应不必要地保留完整 weight trace；先明确定义模式选择，已支持的冻结分支不退化。保留非 contiguous tensor 语义、普通 in-place 版本错误、共享/取负/复合 slots、sum/mean loss、AdamW 更新、不同 Device 独立并发及高阶求导拒绝。前向成功但随后不 backward 的图析构也必须释放资源。

## 6. M13-R：Factorized Pauli Propagation（仅研究，非交付依赖）

### 6.1 为什么有潜力

若传播后的算符确可写为 A⊗B，且 A/B 作用在互不重叠的 wire 集合，终端状态对该分区为乘积态，则：

```
A = Σ_i a_i P_i, B = Σ_j b_j Q_j
K_flat = K_A × K_B （无零项/重复时）
⟨A⊗B⟩ = ⟨A⟩⟨B⟩
```

135²=18,225 的假设结构下，两个因子的系数项合计为 270，较显式笛卡尔积少约 67.5 倍（不计元数据、因子组合数和后续展开）。这不是已证实的 Butterfly 压缩率或时间加速。

对每个样本分别计算乘积，输入/权重梯度用乘积法则。若 θ 同时影响 A、B，必须累加两个因子的梯度；加权 batch 中不能将两个独立的 batch 平均值相乘。零期望因子仍可具有非零导数，禁止除法。更一般的表示 `Σ_r ⊗_j A_{r,j}` 的存储量与因子个数、秩 r、归并成本共同相关。

### 6.2 必须拒绝的错误推断

- 原始电路具有 Butterfly 树结构，不代表反向传播的所有算符一直可因子化。
- 独立分区的局部门及固定局部噪声保持张量积结构；跨分区 CNOT 等 Clifford 虽对单个 Pauli word 是带符号置换，但可使两个因子的像支持重叠，通常不能再按原分区分解期望。双线非幺正/纠缠门同样需要单独证明，不能因为 Clifford 不增加单词分支就假定独立性保持。
- 最终输入乘积态不意味着任意重叠算符的期望等于各自期望乘积；相消、符号、归并及共享参数导数仍要完整处理。
- 不能对 LocalTruncated 直接因子化：逐因子截断与展开后的全局门级 mask 一般不同。

### 6.3 限时 PoC 与退出标准

只批准独立 research/benchmark 脚本，不改变 Device、生产 PauliSum、梯度引擎或公开 API。建议上限两开发日（维护者可调整），先执行 32Q 逐门结构诊断，再决定是否继续；无真实门表则只做合成 oracle 并注明不具备真实立项证据。

1. 记录每个 observable 反向的 wire support、跨分区门、项数、合并前后、因子秩/大小；找到具体能够避免笛卡尔积的连续区间。
2. 用两个独立子线路和已知张量积 observable 做正向 fixture；用跨分区 CNOT/旋转/CorrelatedXXFlip、重叠支持、相消做负向 fixture。以小规模 dense 与现有 flat Exact 对照全部 values/dx/dw，含零因子、共享权重、正负 cotangents。
3. 初版只证明严格 disjoint 因子路径；遇到不支持的跨分区操作，研究脚本在安全上限内精确展开或明确报告不适用/资源失败。禁止近似 factorization 或隐式有损截断；不要求实现通用算符 Schmidt 分解。
4. 与 M12/M13 当前最优有效路径同机配对，报告真实可用测量数、可用门区间、因子大小/秩、实际 flat 展开次数、PMR/RSS 与时间。建议只有在真实 32Q workload 中至少一个事先登记的代表路径达到 ≥2× 量子层时间收益或 ≥50% PMR 减少（时间不超过基线 1.25×），且覆盖有意义的真实测量/时间比例时，才另提生产 ADR。单独合成的 135×135 乘积不是立项依据。
5. 若跨分区门导致几乎立即展开、秩快速增长、仅少数低成本 observable 可用或求导/预算成本抵消收益，则终止，保留研究记录；不占用 M13 生产功能的验收路径。若后续立项需另定表示、词条预算、exact 数值误差、训练结构支持和新 T 编号。

## 7. 预登记测试与性能验收

下列编号是在已知 T66–T73 后的建议预留，落库前先核对最新 SDS，若冲突保留既有编号并明确映射。M13-0 的 32Q 验证可追踪为 T72 补充，不重复定义 M12 已交付需求。M13 context 条目仅立项时启用。

| ID | 条件 | 验收 |
|---|---|---|
| T74 | 必做的 M13-0 | 32Q B32/B96 M12 vs v0.0.6 Shift，same-wheel 消融，归因和内存证据；预登记 context 收益、决定实施或不实施 |
| T75 | context 条件立项 | 小规模 dense、M12 no-context 对照 forward/dx/dw；H/RY、零因子、结构零、固定噪声、跨 limb、空/共享 slots；None/1/16/大于有效门数 checkpoint；M 次 forward initial sweep，backward 0 次独立 initial sweep，replay 独立计数 |
| T76 | context 条件立项 | PMR 精确临界、retained+scratch、跨测量总预算、forward 构建失败/terminal/replay/worker 失败、同设备重建、显式关闭/丢弃、重复/并发消费、1/2/4/8 线程、GIL、ASan/UBSan/适用 TSan；Torch opt-in 时加 retain_graph、冻结、链式法则、外部别名和多 outstanding graphs |
| T77 | context 条件立项 | 双平台真实 32Q 配对收益门槛、16Q 回归、完整 T01–T73 中已启用项回归、旧 API 兼容、CI、隔离 wheel；未达收益不交付该 feature |

必须先修复或确认 M12 audit 中基准汇总器错误值、产物身份和样本完整性门禁。每例至少两次预热、七次正式采样，独立进程或受控配对交错次序；记录完整配置、median/MAD、原始样本、实际调用路径、编译器/flags、CPU/vCPU、内存、线程、WSL2 限制、版本与 wheel/hash、导入路径、源码提交或工作区 digest、数据/模型/脚本指纹。禁止用仅 backward 的快值隐藏 forward trace 成本；Context benchmark 包含创建、消费和释放，以及不 backward 及多 outstanding graph 的内存生命周期测试。明确预算异常、OOM、timeout，不丢弃失败点。正确性同时核对 loss、dx/dw、经典梯度、optimizer update，数值容差及病态输入策略沿用 M12，不能事后放宽目标并声称通过。

Tracker 建议新增 context-specific 指标（仅启用路径时）：`retained_context_bytes`、`context_lifetime_peak_bytes`、`context_reused`、`native_propagations`、`recomputed_steps` 的明确 phase 归属。`native_propagations` 和 `recomputed_steps` 沿用原有语义，不重复统计 initial sweep 的 `pauli_stats`，不把实际 replay 隐藏。逻辑 executions 与实际传播次数分离。

## 8. SDS 修订指令（交给下游 Agent）

本次任务只修改 SDS/ADR/追踪文档，不实现生产代码。先核对 AGENTS.md、当前 develop 的 SDS、CONTEXT、M12 ADR 及最终整改状态；不得把本次读取的历史工作区当作当前 HEAD。建议使用 M13 名称；若最新里程碑编号已占用，以维护者决定映射并保持旧 ID 不变。

| SDS 部位（以现有标题定位） | 修改要求 |
|---|---|
| §1 功能需求 | 建议 FR-17a = 32Q profiling 与真实验证（必做）；FR-17b = 显式 context（条件）；FR-17c = Torch opt-in 复用（条件）；FR-17d = 结构化传播研究（P2，不承诺生产） |
| §7 共享数学/梯度 | 保留 FR-16 数学契约，新增 context 只改变存储与跨调用重算日程；terminal/support 分离、每测量独立、权重 seed 与零因子不变 |
| §8 Device/共享/Torch | 修订 M12 “无跨调用缓存” 为“默认无缓存；条件启用的显式上下文受新契约约束”；所有已有签名与返回默认值不变；若未立项 API 仅为草图 |
| 资源与并发章节 | 增加 owned resource、跨阶段真实 PMR、保留字节、状态机、异常释放、GIL 和 Tracker phase 计量；旧词条预算语义不变 |
| §11 测试矩阵 | 建议 T74–T77，标注条件项，保留 T01–T73、T71 延期、T72/T73 的实际状态 |
| §12 Benchmark | 新增 32Q B32/B96 配对及 context 总量子层时间门槛、内存上限、真实整步归因；不将候选目标写成实测结果；保留历史失败和预登记 |
| §13 里程碑 | 新增 M13-0（必做）；M13a/b（门禁后启用）；M13-R（限时研究，可独立结束）。未通过门槛允许 M13 以 profiling/研究决策关闭，不强迫新增功能 |
| §14 风险/PoC | 记录跨测量缓存累积、快照失效、retain_graph、因子化适用条件及终止条件；通用 broadcast、FP32、GPU 等延期 |

在 CONTEXT 区分计划、用户报告、合成测试、真实配对证据和已提交/未提交状态。若 M12 完整 T72 性能目标需调整，必须单独记录维护者批准的范围/目标决策，原始未达标数据仍保留；不能借 M13 立项自动关闭旧验收项。正式交付前要求现有 M12 及本阶段已启用测试实际通过、无新增阻塞性问题、文档和实际 API 一致、远端门禁及 wheel 验收通过。

## 9. 最终选择与下游执行顺序

1. 先完成 M12 审计整改及最终 CI，取得真实 32Q 冻结样本和线路；使用原生输入/联合 VJP 复测 B32/B96。此项优先于所有新生产开发。
2. 根据 M13-0 结果决定是否开发上下文。只有重复 initial sweep 和可接受的保留状态确实构成收益时，才做最小 PoC；若未过门槛则保留 M12 现有接口，不再扩大。
3. 因子化传播仅做限时研究，单独记录 Go/No-go，不成为 M13 合并阻断项；没有结构与真实收益证据不修改核心表示。
4. 下游先提交 SDS/ADR diff、FR/T 编号映射、待确认的性能登记值、当前 M12 状态和数据获取清单，等待实现授权。本 ADR 不授权 commit、push、merge、发布或修改生产代码。
