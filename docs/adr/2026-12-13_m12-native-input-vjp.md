# ADR：M12 原生输入 VJP 与可微 Shared Batch

- 日期：2026-12-13
- 状态：采纳显式路径，实验实现，性能验收开放
- 基线：develop@ffaeec597b133a7b9f367a2836d4de7daeefb3c349d9eab1049c8ee03fd41ca7
- 追踪：FR-16a–e、T66–T73

## 0. 落库决策

M12a/b/c/e 立项。T71 延期，普通广播继续 broadcast_expand。已核对 M11.5 审计修复，
共享 cotangent 非零跨度上限为 2^40。沿用显式报错策略及原有 slot 相对位置。
M12 不指定版本，不关闭 M11.5 的未验收项。下列用户反馈及历史分析保留原始时间口径。

- native 保留 shared_native，增加 shared_input_native、shared_joint_native，
  三者均释放 GIL。input-only 调用前向传播，joint 在 Cached Reverse 初始 sweep
  结束处调用一次只读 terminal hook，不在 replay 中调用。按序消费每个测量的
  PMR 梯度行。计数采用 batch_size 和 input_vjp_contractions，后者包括零权样本。
- 不除以 overlap。遍历非 I 位，保存左积，逆序更新右积。X 的导数为 Z，Z 的导数为 -X。
  乘积的有效数保持在 [2^-450, 2^450] 或零，试乘越界时从原因子 frexp 重新计算。
  左右积合并后再恢复指数。非零贡献舍入为零或非有限时报错。归约仍有 FP64 相消风险。
- 桥接模块 pennylane_pauliprop.torch 不在基础包导入时加载。要求 numeric 模板，
  显式 slots，先检查广播，再绑定数值并复制 tape。保存 Tensor 版本与设备配置快照。
  只允许 CPU float64；没有跨步缓存。实际证据见 CONTEXT 和 benchmarks/m12。

## 1. 背景与证据等级

### 1.1 用户报告（尚未独立复验）

针对 PauliProp v0.0.6，用户观察到普通 PennyLane broadcast 可前向与求导，但通过 `qml.transforms.broadcast_expand` 展开为独立 tape。在 `interface="torch"`、`diff_method="device"`、`device_vjp=True` 的 B=4 电路 `RY(x); RX(w); expval(Z)` 中，报告 4 个 tape、4 次 executions、4 次 native_propagations。

现有显式共享接口为：

```python
y = dev.shared_forward(suffix, angles, hadamard=True)
dw = dev.shared_vjp(suffix, angles, cotangents, hadamard=True)
```

用户的 Butterfly/多模态量子融合模型需要将梯度传回经典编码器。现有 `q4multi/shared.py` 使用批量 Parameter Shift 补齐输入梯度；B=32、N=16 时需额外 2BN=1024 组偏移输入。用户报告此前量子部分曾加速 62.8×。该数字是已有 M11.5 应用反馈，**不是 M12 基准或已独立验证的性能结果**。1024 是偏移输入组数，不是必然的 native propagation 次数；旧共享实现可把多组偏移放入一次共享调用，若分块则需记录实际调用数。

### 1.2 已读取的历史设计（独立于最新发布状态）

历史附件 `PauliProp_M11_5_a85ab03_worktree.zip` 中的 SDS、M11/M11.5 ADR 与 Device 实现确认：

- `product_prefix=N` 是单 tape 非训练 H/RY 前缀优化；显式共享入口是另一条路径，不能同时设置 `product_prefix`。
- 显式共享使用已绑定的单一原生后缀 `QuantumScript`、Exact/Hash/FP64、固定实系数 expectation、`angles[B,W]`、`hadamard` 布尔值；输入非训练，旧 weight VJP 返回按 tape trainable slots 排列的 `[P]` 总和。
- 默认普通 tape batch 的返回结构不变；每个 observable 独立传播；终端 structural support 用于初始化 weight dual；M10 checkpoint 可重放；固定噪声含 M11 CorrelatedXXFlip。
- 历史 M11.5 SDS 的 §7.6、§8.6、§9、§13.6 与 T59–T65 已定义相关契约。

上述是本 ADR 的参考设计基础，**不证明 v0.0.6 最新源码逐行相同**。本次没有访问最新 GitHub 主分支、安装 v0.0.6 或运行用户的外部训练脚本。M11.5 的高动态范围审查发现是否已修复，也必须由最新 checkout 的证据确认。

## 2. 决策、范围和非目标

M12 的首要交付是 Native Input VJP、Joint Input & Weight VJP 以及可选依赖的 PyTorch 一阶可微桥接。保持 FP64 Exact 及共享线路的数学意义，不引入隐式近似。自动识别普通 QNode broadcast 的共享前缀是第二优先级，只有在真实 PennyLane 返回契约、参数槽位映射及成本证明后才实施。

| 范围 | M12 决策 |
|---|---|
| 已支持的每线 RY 或先 H 后 RY 输入编码 | 必须支持解析输入 VJP |
| Shared Forward、weight-only VJP | 必须保持向后兼容 |
| input-only / joint input-weight VJP | 必须交付 |
| PyTorch CPU FP64 一阶自动微分及经典链式求导 | 必须交付 |
| 满足限制的 QNode 自动共享 broadcast | 条件立项；T71 按立项启用 |
| 普通 broadcast 展开、普通 Device batch | 保留既有能力和 shape |
| 任意广播后缀、纠缠输入、data re-uploading | 不承诺 |
| Shared LocalTruncated / ApproximateRewind、FP32、GPU、分片存储 | 非目标 |
| 共享概率/方差、可训练噪声/observable、二阶导数、JIT/vmap | 不扩大已有范围 |
| JAX / Autograd 新共享自动微分桥接 | 非必做；保留已有普通接口支持，不宣称新桥接已支持 |
| 跨调用持久化 trace / 跨优化器 step cache | 非目标 |

“Exact”表示不进行有损截断、导数对应同一数学模型，不意味着无限精度或不同归约顺序逐字节相同。禁止默默增加截断、切换 Rewind、降低精度、放宽默认资源限制或调用其他模拟器来满足性能目标。

## 3. 数学契约

### 3.1 输入、线路和输出

采用 `U(x, θ) = Uθ E(x)`（右侧先作用）。含已有固定噪声的后缀记作线性量子通道 `Eθ`，同一 batch 共用一个已绑定后缀。令 B 为样本数，N 为编码 wire 数（本阶段等于共享入口解析出的物理宽度），M 为 native observable 数，P 为后缀训练槽位数。`g[b,m]` 是 loss 对输出的上游 cotangent，不额外除以 B 或 M。

```text
Eθ†(O_m) = Σ_Pword c[m,Pword](θ) Pword
φ_b(Pword) = ∏_i f[Pword_i](x[b,i])
y[b,m] = Σ_Pword c[m,Pword](θ) φ_b(Pword)
```

以下使用 `Q` 表示 Pauli Word，以免与槽位数 P 混淆。I 局部因子为 1，Y 对实乘积态为 0。角度以弧度表示。局部导数严格遵循编码门序：

| Pauli 因子 | RY(x) | 导数 | H 后 RY(x) | 导数 |
|---|---|---|---|---|
| I | 1 | 0 | 1 | 0 |
| X | sin(x) | cos(x) | cos(x) | -sin(x) |
| Y | 0 | 0 | 0 | 0 |
| Z | cos(x) | -sin(x) | -sin(x) | -cos(x) |

不得将 H 后 RY 与 RY 后 H 混淆，不改变已有 `hadamard=True` 的含义。通用 H/RY 前缀及多个角对应一个 wire 的可训练解析不是本次显式共享接口的必做范围。

### 3.2 输入 VJP

```text
dx[b,j] = Σ_m Σ_Q g[b,m] c[m,Q] f'[Q_j](x[b,j]) ∏_{i≠j} f[Q_i](x[b,i])
```

`dx` shape `[B,N]`，不同样本的输入梯度保持独立；不能沿 batch 求和或将 cotangent 隐式平均。输入 VJP 只需最终 canonical 非零 primal 项。若某项的系数恰为零，则其输入导数贡献为零；但若 `φ_b(Q)=0`，不能据此删除该项的输入导数。局部特征为零时可能有非零导数。

### 3.3 权重 VJP（保持 M11.5）

```text
λ[m,Q] = Σ_b g[b,m] φ_b(Q)
dw[j] = Σ_m Σ_Q λ[m,Q] ∂c[m,Q]/∂θ_j
```

`dw` shape `[P]`，按后缀 tape 的物理 trainable slots 顺序，而非框架用户参数顺序。权重 VJP 必须扫描完整终端 structural support，包括非零映射可达的零 primal，不能仅扫描最终非零系数。固定通道严格零映射按 M7/M9/M11 规则消除；不得生成噪声概率导数。

### 3.4 联合计算与传播次数

每个 observable 在一次 joint VJP 中只构造一次共享初始传播/trace。终端 final primal 可用于 input contraction，终端 structural support 用于 weight dual，然后沿用原有 Cached Reverse / checkpoint replay。输入 VJP 不需要对 suffix 反传；input-only 路径不得为了实现方便构造完整梯度 trace/support。weight-only 路径不得分配不必要的 `[B,N]` 输入梯度缓冲。

M 个 expectation：一次 forward 计 M 次 initial sweep；一次 joint backward 计 M 次 initial sweep（加上独立统计的实际 replay），而非 M×B 或 2M。分开 forward/backward 可以各建一次，不要求跨调用缓存。第一版同样不要求跨不同 observable 共享传播。零 cotangent 的任务策略维持旧约定，避免因快捷路径改变验证、异常或统计语义；若要引入跳过，另行明确契约。

### 3.5 前缀积/后缀积与零因子

```text
L[0] = 1; L[i+1] = L[i] f_i
R[N] = 1; R[i] = f_i R[i+1]
∂φ/∂x_j = L[j] f'_j R[j+1]
```

一次前缀扫描、一次后缀扫描，或数学等价的稀疏扫描。禁止无保护使用 `φ/f_j`，尤其禁止根据 overlap 为零提前返回整个输入导数。一个零因子时只可能在其位置产生非零导数；两个或更多严格零因子时全部一阶偏导为零。Y 因子与其导数均为零，可以据此安全跳过整个输入导数。不要将很小的非零因子当作严格零，也不能通过人为阈值删除 Exact 梯度。

最低解析例：RY 编码 `expval(X0 @ Z1)`，x=(0,0)，y=0，dx=(1,0)；`X0 @ X1` 在 x=(0,0) 时 dx=(0,0)；`X0 @ Z1` 在 H 后 RY 编码 x=(0,0) 时 dx=(0,-1)。I 的输入导数恒零；Y 及含 Y 的词对实编码的一阶输入导数恒零。

### 3.6 复杂度的口径

令 K_m 为第 m 个传播后非零 canonical Pauli Word 数，S_m 为终端结构支撑数。若每次遍历 N 个位置，输入收缩时间为 `O(B N Σ_m K_m)`；朴素批量 Parameter Shift（2BN 组偏移输入，每组重新做 N 位收缩）为 `O(B N² Σ_m K_m)`。稀疏实现可按实际非 I weight 计量，并报告多 limb 解码成本。weight dual 的成本仍为 `O(B N Σ_m S_m)` 加既有反向成本。算法复杂度不含固定线路传播、Python 转换、checkpoint replay 及归约常数，不等价于固定倍数的实测加速。

## 4. Native 和 Python API 契约

以下是待实现 API，名称优先沿用反馈和既有入口。落库前核对最新签名。

```python
# 已有：保持参数、默认值、NumPy 数值返回和异常语义。
y = dev.shared_forward(suffix, angles, hadamard=False)  # [B, M]
dw = dev.shared_vjp(suffix, angles, cotangents, hadamard=False)  # [P]

# 新增：显式选择输入导数。
dx, dw = dev.shared_vjp(
    suffix, angles, cotangents, hadamard=False, return_input_grad=True
)
dx = dev.shared_input_vjp(suffix, angles, cotangents, hadamard=False)
```

`return_input_grad` 为严格布尔、默认 False，保持旧调用返回一维数组（不改为 tuple）。input-only 使用前向传播，不依赖训练槽位个数；对于合法后缀，即使无训练槽位也应返回正确 dx。joint 在 P=0 时返回正确 dx 与 `[0]` 形状的空 dw（长度为零，而非含一个 0 的数组）；B=1/N=1/M=1 不 squeeze；B=0 与空测量按既有共享规则拒绝。固定噪声概率、observable 系数、shots、后缀广播及其他不支持项沿用既有严格校验；不得通过 input-only 路径绕过非法训练槽位或原始 tape 验证。角度为 finite real `[B,N]`，cotangent 为 finite real `[B,M]`；与现有 wire order 和动态 wire 契约一致，编码独占 wire 显式声明。无损 Hash、无 `product_prefix`、固定实系数 expectation 的限制不变。

**明确两类 API：** 低层数值入口接受已绑定的数值（非训练数组），显式 dx/dw 是调用者所需的 VJP 值，不自动连接框架计算图。不应仅删除 `_batch_matrix()` 的 `requires_grad` 检查后直接 `np.asarray()`/`detach()`，造成静默断链。已有 numeric API 的拒绝语义保留；可微输入由下面的专门框架桥接持有原始 Tensor、按需安全提取数值并返回梯度。

Native 接口可新增独立的 joint binding 或带模式字段的内部结果，具体由开发 ADR 细化。已有 `_core` 私有签名如需扩展，必须同步 Python/测试/二进制 wheel 的兼容版本，防止混用旧扩展。禁止 Python 实现 joint 时分别调用两次原生传播再称为共享 joint。

## 5. PyTorch 可微桥接（M12c）

### 5.1 推荐设计

采用可选 Torch 依赖的显式桥接（如 `torch.autograd.Function` 或等价封装），不要让核心安装依赖 Torch。建议以绑定后的 gate-slot Tensor 和 angles Tensor 为可微输入，同时传入不可变的 suffix 模板/参数槽位映射和非张量配置。

```python
# 逻辑草图，具体类/模块名由实施时决定，不是现行 API。
# 在 PyTorch 图中构建物理参数槽位，而不是先 detach 用户权重。
slots = torch.stack([weights[0], 2 * weights[0], -weights[1]])
y = differentiable_shared(device, suffix_template, angles, slots, hadamard=True)
loss = loss_fn(y, target)
loss.backward()
```

前向：以有效数值绑定一条 suffix，调用共享前向并返回 `[B,M]` Tensor。后向：接受任意非平凡上游 cotangent，按 `ctx.needs_input_grad` 选择 input-only、weight-only 或 joint VJP，返回对应 Tensor 梯度；未请求的梯度返回 None。采用 `save_for_backward` 或等价的生命周期/版本检查，不能在 backward 读取已被 optimizer 或其他调用修改的新权重、原 tape 或 device 配置。明确 CPU FP64 为首个强制支持范围；其他 dtype/device 要么经单独验证明示转换与返回 dtype/device，要么显式拒绝，不能暗示 native CUDA 或 FP32 已支持。支持非 contiguous CPU Tensor 或明确拒绝；支持的转换不改变逻辑元素顺序。

### 5.2 经典链式法则

对于 `θ_slots=(w0,2w0,-w1)`，native 返回 `(g0,g1,g2)`，框架应得到 `(g0+2g1,-g2)`。重复变量、经典缩放/取负、复合门分解和多个物理槽位必须正确处理。可先限定已合法分解的原生 suffix，提供用户在 Torch 图内显式构造 slots 的方式；若声明支持自动分解，则必须保持分解对应的可微参数映射，不可仅靠相等浮点数推断参数同源。

低层数值接口仍要求调用者保证共享后缀与输入数据的独立性。框架桥接允许 angles 来自可训练的经典编码器，梯度通过 dx 继续回传。若同一个上游 Tensor 同时产生 angles 与共享 slots，只有在框架显式维护两条独立输入边并能正确合并两项链式贡献时才允许；否则第一版明确拒绝该组合，尤其不能误将样本相关后缀参数当作共享。此扩展不得悄悄放宽旧 M11.5 入口或自动 QNode 的 eligibility。

### 5.3 一阶及状态限制

桥接仅承诺普通一阶 backward；高阶梯度、`create_graph=True` 的二阶需求、compile/JIT/vmap 等不宣称支持，应明示或通过框架机制拒绝。支持常规多次 backward（retain_graph 若支持须测试）并禁止使用失效 trace。训练权重每次更新必须重新绑定，当前阶段不持久化跨调用 Pauli trace。

## 6. 自动 Shared Broadcast Dispatch（M12d，条件立项）

不删除全局 `qml.transforms.broadcast_expand`。先保留原普通 QNode 的展开语义；仅在原始 tape 尚未丢失参数来源和广播信息时识别满足条件的 fast path。

候选 eligibility：Exact/Hash、解析执行、支持的 H/RY 乘积态前缀、前缀内所有样本变化可映射成 `[B,N]`，后缀是同一结构/值/训练槽位/固定噪声/测量定义，且能证明参数独立性及框架链式映射。禁止仅按不同 tape 中浮点数相等判断共享。需要支持标量参数与广播前缀参数的正确对齐，不得误将后缀广播当作共享。非法概率广播、训练噪声等必须在原始 tape 层检查，不能被展开或 fallback 掩盖。

最大风险是 PennyLane Device 的每 tape VJP 与共享聚合 VJP 的语义不同：普通已展开 batch 要求逐 tape 梯度，不能把 `[P]` 聚合结果复制到 B 个 tape；单个未展开广播 tape 也必须严格满足固定版本所要求的参数级 shape、测量结构、参数来源及外部链式法则。先做真实 PennyLane 0.45.1（或最新版 SDS 固定版本）PoC，覆盖 `device_vjp=True`、`best`/`device`、单/多测量、重复参数、广播参数与标量参数混合、`qml.execute` 异构 batch、显式非法输入。确认真正启用共享才允许声明加速。

对合法但不满足共享 eligibility 的普通请求，继续原有 PauliProp broadcast_expand；对显式共享 API 的不合法请求，明确报错。禁止捕获资源或数值错误后悄悄改走其他路径。parameter-shift/finite-diff 继续原有语义，除非独立证明兼容且另行批准，不自动改为 native joint VJP。若 PoC 无法安全实现，保留显式 Torch 桥接，T71 标为未立项/延期，M12a–c/e 不因此阻塞。

## 7. 数值稳定性及 M11.5 遗留问题

本 ADR 不假定历史审查整改已经进入当前 v0.0.6。开发前先确认最新数值策略、审查关闭记录及回归。复用已确认的稳健收缩策略；若未关闭，M12 不得把原风险扩散到 dx。

- M115-01：B=2，两个相同 X 测量，θ=0，cotangents `[[1e16,-1e16],[1,0]]`；解析 weight 梯度 1，旧共享归约曾丢失为 0。固定顺序仅保证确定性，不保证消减稳定性。
- M115-02：`1e300 * sin(1e-200)^2` 仍可表示为约 `1e-100`；先计算无权 overlap 可能下溢为零。新增 dx 也要检查大系数/小前后缀因子组合。
- M115-03：极大有限 cotangent 的中间 seed 溢出不应被默认为正常零梯度或返回 NaN/Inf；对恒等测量的真实零导数，按最终确认的数值契约稳定处理或明确报错。

前缀积/后缀积实现须评估带尺度乘积（如 mantissa/exponent 或等价策略）、权重乘积的运算顺序、补偿/多分量累加及最终转换。单一 FP64 Kahan 累加不能保证保留后续跨测量相消所需的小量。可采用已验收数值策略或经 ADR 确认的条件范围/显式 `NumericalError` 策略，不允许沉默地返回错误有限梯度或单纯放宽测试容差。极值的可表示解析结果与真正超出 FP64 表示范围须区分；正常规模与病态输入的误差口径须分别说明。不得引入 fast-math 或依赖不同平台 `long double` 精度的未声明假设。

建议普通小规模参考沿用现行 SDS 容差（历史合成参考 atol=1e-12/rtol=1e-10），对有限差分采用预登记步长扫描和对应误差。极值反例另用解析/高精度或带尺度参考，禁止绝对容差掩盖 `1e-100 -> 0` 等相对误差。新旧路径因重排不要求 bitwise 相同，同一新路径沿用既有确定性要求。

## 8. 资源、并行、GIL 与 Tracker

1. 局部特征和导数 `O(BN)`；每个 worker 的前后缀 scratch 为 `O(N)` 或实际 Pauli weight。允许每个 measurement worker 拥有受预算约束的 `[B,N]` 局部 dx（或有界分块）；最多 `threads` 行/窗口，按测量顺序归约。不得默认物化 `[B,M,K,N]`、`[B,M,N]` 全部导数或无界 `[B,K]` 特征矩阵。完整 Jacobian 不是 API 必需产物。
2. 单次 shared 调用沿用同一 native PMR scope，局部特征、梯度 scratch、worker 输出暂存、checkpoint、trace、support、dual、重放均按既有规则计入。拥有型最终输出及明确的不可变输入排除项不变；不能把工作缓存伪装成输出逃避计量。所有维度乘法、索引、计数和字节计算检查溢出。`max_gradient_terms` 约束适用的权重梯度 trace/support；input-only 不构建这些对象，继续遵守传播词条及 PMR 上限，不人为使用无关 trace 预算。默认上限不提高。
3. 优先沿用 measurement-level ordered windows；不新增嵌套并行。按固定 Pauli 词、样本、测量次序累加；不得对共享 dx/dw 进行无序 atomic FP 加和。不同线程数下同一路径的数值/异常顺序维持 SDS 契约；预算临界峰值随并发分配重叠变化的既有限制仍成立。
4. Native 输入完成转换及所有权校验后释放 GIL；纯 C++ worker 不触碰 Python/Torch 对象，返回和异常翻译重新获得 GIL。失败必须回收 worker、释放 PMR/trace、不返回部分 dx/dw；同 Device/同资源重试成功。活动 Tracker 不进行并发写入。checkpoint move-only 等已整改所有权约束不可退化。
5. Full trace 默认，joint/weight-only 显式 checkpoint 可重放；input-only/forward 不重放。重放不重复输入收缩、不改变逻辑传播统计、不乘 batch 数。间隔 1/单段可能不节省内存，保持 M10 契约。

建议 Tracker 口径如下（名称应核对最新版，可复用现有同义字段）：

| 字段 | 计量口径 |
|---|---|
| `native_propagations` | 每次调用完成的 native observable 初始传播数；B 不重复计入 |
| `trace_builds` / `reverse_sweeps`（如提供） | weight/joint 每 observable 一次；input-only 为零 |
| `recomputed_steps` | checkpoint 实际非 no-op 重放次数；input-only/forward 为零（按既有缺省字段规则记录） |
| `input_vjp_contractions` | 建议定义为成功完成 input contraction 的 `(sample,native observable)` 数，正常完整调用 B×M；非 Pauli 项数或 FLOPs，零 cotangent 任务口径明确 |
| `shared_batch_size`（或现有 `batch_size`） | 本次调用实际共享样本数 B |
| `peak_workspace_bytes` | 同次调用 PMR 峰值，含新增临时梯度缓冲 |
| `shared_batch_used` / `shared_batch_fallback_reason` | 仅自动 dispatch 立项时记录；原因不含用户数据 |

普通 Device 的 executions/derivatives/batch 等框架逻辑计数不擅自重定义。对失败计数、历史字段是否存在及批次记录顺序沿用已有规则并测试；不得用 executions 减少替代真实 native 工作量证据。

## 9. 实施切片及依赖

| 阶段 | 任务 | 可测交付物 |
|---|---|---|
| M12-0 | 冻结 v0.0.6/实际旧路径及真实 workload；核对 M11.5 整改 | 版本与来源记录、旧 Shift 实现、配对采样、数值策略及预登记门槛 |
| M12a | 局部导数、稳健乘积扫描、input-only 收缩 | T66–T67；无 shift、无 Cached Reverse trace |
| M12b | Joint Input & Weight VJP，复用终端 primal/support | T68–T69；单次 initial sweep/observable，checkpoint 兼容 |
| M12c | 可选 Torch 桥接，显式参数映射及链式求导 | T70；真实经典编码器与量子权重均可更新 |
| M12d | 原始 broadcast tape 的共享识别 PoC | T71；通过资格及 shape 验证后才允许实施，不阻塞 M12a–c |
| M12e | 真实 Butterfly 训练及回归、双平台与 wheel | T72–T73；冻结样本、完整训练对照及归档 |

建议代码定位（按实际 checkout 核对）：`cpp/include/pauliprop/propagation/propagator.hpp`（局部特征/overlap）、`cpp/include/pauliprop/differentiation/gradient.hpp`（终端 hook 与 seed、保持原 reverse/replay）、`cpp/bindings.cpp`（共享模式、PMR/有序归约/GIL）、`python/pennylane_pauliprop/device.py`（显式入口与校验）、独立可选 Torch 适配模块、`tests/test_product_state.py` 及新增 `tests/test_shared_input_vjp.py`、`tests/test_shared_torch.py`（名称建议）。基准放 `benchmarks/m12/`。不重写 Pauli algebra、已有噪声 kernel 或整个 Cached Reverse 引擎。

首个开发 PR 建议只做 M12a：先以零特征非零导数、H 门序及有限尺度反例建立失败测试，然后实现 input-only native contraction 和相应 PMR/Tracker；不得为此提前重构通用 broadcast。

## 10. 验收矩阵（T66–T73）

| ID | 验收条件 | 退出证据 |
|---|---|---|
| T66 | 局部/乘积态导数：H/RY 门序、I/X/Y/Z、一个/多个零因子、特殊角度、相消和可表示极值；固定/动态 wire、1/2/4/8 limb 边界（含 512 稀疏宽度） | 独立解析及高精度/带尺度 oracle；不得使用除零或阈值捷径 |
| T67 | Native Input VJP：B=1/2/8/16/32/64、不同样本与重复样本、多测量、正负/零 cotangent、空训练槽位；有/无 H，固定单线及 M11 双线噪声 | 与小规模独立 dense、逐样本参数移位及损失中心差分对照；input-only trace/replay=0，initial sweep=M |
| T68 | Joint Input & Weight VJP：dx/dw 与各自独立 oracle、一阶链式求导、权重结构零；checkpoint None/1/2/16/大于有效门数，含 no-op | joint 与 input-only/weight-only 数值一致；每 observable 仅一次初始 sweep，保留逻辑统计；P=0 形状正确 |
| T69 | 接口、资源及并行：非法形状/值/wire/slot/训练噪声/不支持模式；线程 1/2/4/8，PMR 精确串行边界，收缩、replay 和 worker 失败 | 无泄漏、无部分结果、同资源/同 Device 重试；真实 nanobind GIL、ASan/UBSan 与适用 TSan；不同线程的确定性及异常顺序 |
| T70 | Torch CPU FP64 一阶：非 leaf angles、经典编码器、共享/复合槽位、重复参数、非平凡 loss reduction、冻结输入或权重、非 contiguous 张量策略、重复调用及 optimizer 更新 | 与独立 `default.qubit`/`default.mixed` 或显式逐样本参考比较 loss、dx、dw、经典参数梯度与更新；无静默 detach 或 dtype/device 错误 |
| T71 | 条件立项：PennyLane broadcast fast path、原始 tape eligibility、框架 shape、经典链式求导、合法 fallback、非法请求拒绝 | 真实 QNode 与 `qml.execute` 测试；B=4 用户最小例及多测量例证明确实共享；若延期明确标记，不宣称通过 |
| T72 | 真实训练与配对性能：用户 Butterfly/融合电路与真实输入，固定参数、样本、loss、优化器、线程、预算、checkpoint | 输入 shift=0、joint 初始传播=M、误差门槛通过；原始逐例采样、统计和实际训练步骤达到预登记目标 |
| T73 | T01–T65 完整回归、M12 已立项验收、Linux/macOS quality、sanitizer、隔离 wheel；旧 API 与可选依赖安装 | 最终 SHA/环境/skip 原因/日志，新增 wheel smoke；无新阻塞问题，不将本地 WSL2 wheel 等同正式 manylinux 或 Windows 验收 |

### 10.1 必测反例（可直接写入 TDD 任务）

- `RY(x0) RY(x1)` 输入、无后缀、X0Z1，x=(0,0)，cotangent=1：输出 0，dx=(1,0)，dw 空；X0X1 同点 dx=(0,0)。H 后 RY 版本 X0Z1 的 dx=(0,-1)。
- 权重结构零：`RY(θ)` 后缀，X 测量，θ=0，RY 输入角 0：输出为零、dx=1、dw=1。另选后缀严格零噪声映射检查相应导数应为零。不能以输入导数不需要结构支撑为由删除 weight support。
- 共享非平凡参考：两线输入、CNOT、固定噪声、多个共享 RY/RX 槽位、非对称角度及不同正负 cotangent；密度矩阵或显式 QNode 独立求导，不能只比较两个共用收缩实现。
- 极值：§7 的历史反例以及解析输入导数中小前缀积/大系数或权重的可表示结果；独立检查误差及明确拒绝契约。
- 真实 Torch：`encoder(x)` 输出非 leaf angles，slots 从 `[w0,2*w0,-w1]` 构造；用非均匀 loss 验证 encoder 权重、w0、w1、angles 的梯度，比较至少一步 SGD/Adam（与真实模型相同优化器）。
- 资源：分别触发局部特征准备、活跃 input contraction、权重 replay、measurement worker 中途失败；动态测峰值，不硬编码某标准库的字节数。验证 GIL 释放与多个独立调用的隔离，Tracker 活动时不并发写。

## 11. 性能验收（T72）

### 11.1 硬性算法指标

- 不再生成 2BN 组偏移输入，不调用额外 Parameter Shift；不得隐式回退到逐样本梯度。
- joint 每 native observable 仅一次初始传播及一次权重 reverse sweep；input-only 无 trace/replay。checkpoint 实际 replay 另计。
- 不物化随 `B × K × N` 增长的完整导数矩阵；遵守真实 PMR/词条限制。
- 保持 FP64 Exact 数值及链式求导契约，不通过提高默认预算或减少测量/参数来过关。

### 11.2 基准基线和候选目标

基线不是 M11 完全逐样本路径，也不是默认 qubit 模拟器，而是当前用户实际使用的 v0.0.6 + Shared Forward + 批量 Parameter Shift 输入梯度 + Shared Weight VJP 端到端实现。M11 旧路径可作为历史补充，不能用于计算 M12 新增加速比。

| 指标 | 候选目标，M12-0 后预登记 |
|---|---|
| 原生 input VJP 对现有完整 Shift 输入梯度路径 | 至少 5× 加速 |
| joint 量子 backward 对现有 input Shift + weight VJP | 争取 ≥2× |
| 完整训练 step 对当前 v0.0.6 工作流 | 至少 1.5× 作为初始目标 |
| 峰值工作区及 RSS | 报告配对数据，不预设未经 profiling 证明的百分比；不允许无界特征/导数矩阵 |
| 精度 | 预登记绝对/相对误差与病态输入策略；loss、dx、dw、经典梯度、优化器更新一致 |

这些是候选目标，不是已经测得或无条件承诺的收益。必须在优化前用真实样本确认计时边界、硬件及基线，再通过 ADR 登记。若未达到登记目标，保留所有结果，说明瓶颈并决定继续优化或缩小交付范围；不可在事后任意放宽目标并声称通过。

### 11.3 配对方法和最小矩阵

真实 B=32、N=16（用户报告）；M/P 由实际 Butterfly 脚本核实，历史 M=48/P=16 仅作为合成/历史参考，不假设新 workload 完全相同。固定输入数据、参数、测量、随机 seed、optimizer state、loss sum/mean 及预算。对照 A=旧 Shift+weight，B=new input-only+weight（分开，归因用），C=joint，D=完整 Torch 桥接训练 step。记录全部路径的实际传播、trace、replay、输入收缩、前向和 backward 次数；旧 Shift 若分块，记录块数和实际传播次数。

最小性能矩阵：macOS arm64、WSL2 Linux x86_64 各自同机 Release；B=1/8/32，线程=1/4，checkpoint=None 与代表性间隔，含小规模正确性和真实 workload。先至少两次预热、七次正式采样（或最新 SDS 更严格要求），保存全部样本、median/MAD、同次调用 PMR、独立进程 RSS 高水位、数值误差、OOM/超时/预算失败。固定 BLAS 线程，记录 CPU/vCPU、内存、WSL2 资源限制、编译器、flags、依赖、完整 Git SHA、wheel/hash、训练脚本及数据指纹。比较同机时间，不直接用跨平台绝对时间相除。量子 forward、input backward、weight backward、joint backward 和完整训练 step 分别计时，不能把单一收缩 kernel 加速当作整模型加速。

真实脚本/数据尚未取得时，仅可完成合成正确性及预研；明确 T72 待验收，不将 B32 合成数据或 62.8× 历史报告代替真实结果。M11.5 尚未关闭的 T64/T65 应另行保留。

## 12. DoD、发布与风险

- 合并候选必须通过已立项的 T66–T70 与 T73、原有支持范围回归，以及 §7 数值问题处理；真实训练 T72 是完整 M12 关闭的必要条件。若允许早期实现切片合入 develop，必须明确未完成的里程碑/实验接口，不能宣布完整 M12 或端到端性能已验收。
- T71 条件立项，不阻塞显式接口。若立项而失败，撤回该 fast path 或记录延期决策，保持普通广播正确性。
- macOS 和 WSL2 开发证据、GitHub 托管 CI 门禁、正式 wheel 及 Windows 原生可行性按现行 SDS 分工。Torch 为可选依赖，至少在真实集成环境完整跑 Torch 测试；缺失可选依赖的 skip 不能作为该能力通过的证据。
- 发布线与开发线分离，更新双语 README、支持表与 wheel smoke；不在本 ADR 指定 tag、PyPI 上传或提前声明支持。

主要风险：实际耗时仍由共享后缀 Pauli 项数/weight trace 主导；输入收缩优化未必达到完整训练目标；高动态范围归约和乘积极值；自动广播参数来源丢失；Torch state/lifetime/经典链式映射；测量 worker 的新增 `[B,N]` 缓冲及 PMR 峰值。通过 M12-0 profiling、独立 oracle、显式 API 优先、受控有序归约及阶段门禁控制风险。若后缀传播主导，应据新证据决定下一优化，不在本里程碑顺便实现 FP32、分片或 GPU。

## 13. 替代方案及最终选择

| 方案 | 决策依据 |
|---|---|
| 继续批量 Parameter Shift | 可作为参考及基线，但重复收缩成本随编码维度增加；不作为 M12 新内核 |
| 通用原生广播 | 样本相关后缀通常无法直接复用系数，接口和资源设计成本高；延期 |
| 将输入角重新放入 Pauli 传播并训练 | 会恢复 M11.5 试图消除的分支与重复 trace；保留旧普通路径，不作为共享优化 |
| 跨前后向缓存全部 Pauli 展开/trace | 可能减少重建但引入参数失效、对象生命周期、PMR 及并发问题；本阶段不需要 |
| 终端解析 input contraction + 既有 weight dual/reverse | 首选。最小数学扩展、直接满足真实需求、保持既有微分引擎和资源边界 |

**最终建议：先完成原生 Input VJP 与 Joint VJP，再完成可微 Torch 接入；自动 QNode 共享必须通过资格和形状 PoC 才可实施。M12 的价值以真实混合模型的端到端训练结果衡量，而非更多广播语法。**

### 2026-12-14 审查补充

Torch 的版本计数无法发现外部 NumPy 写入。保存一份 O(BN) 的 CPU 角度快照供两次
求值复用，另保留原始 Tensor 的版本检查。槽位在绑定时已转为数值并深复制。
不引入跨调用缓存。双精度 dual 延迟报告中途下溢，直到排除后续严格零因子。
不改变常规 FP64 归约顺序或承诺病态消减精度。

依据[实测](../../benchmarks/m12/README.md)，本轮仅集成 M12a–c 实验接口和
M12e 验证工具。T71 仍延期，T72 未满足完整性能目标，T64/T65 不随本次关闭。
