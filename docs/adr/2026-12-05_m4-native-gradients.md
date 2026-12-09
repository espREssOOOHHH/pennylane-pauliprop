# M4 原生一阶梯度与 Rewind 对照

日期 2026-12-05（Asia/Shanghai）。

## 梯度语义与预算

- Cached Reverse 将每次保留的结构词与数值 primal 分开。无损掩码允许结构零词参与逆向 gather，因此 `RX(0)` 和多门相消后的导数仍可从最终的 overlap seed 回传。系数阈值为正时，选择来自归并后的 primal。仅启用权重截断时，按词的权重筛选结构词。
- Forward AD 维护一个方向的 tangent。它和 Cached Reverse 使用同一个 primal 归并和截断实现，因此联合执行返回同次运算的期望值。VJP 按测量分别求导并累加，保留每项测量自己的截断路径。
- Cached Reverse 用 `max_gradient_terms` 约束各步保存的 primal 和结构词条总量。JVP 按每步实际写入的不同 tangent 键计数，重复贡献共享同一个键，归并前相消的零键仍占用槽位。Rewind 按步限制结构 support。预算不足会抛出异常，用户可显式调整预算或选择 Rewind 估计，代价是梯度语义随之改变。
- PennyLane 在设备预处理中分解受支持的复合门并展开广播，再对用户参数与原生门参数之间的经典表达式应用链式法则。低层设备直接接收已预处理的 tape。单参数、单测量的 Jacobian 叶节点使用零维 NumPy array，以满足 PennyLane 0.45.1 的 Jacobian product 处理。

## Rewind

实现按原电路顺序遍历逆门，用生成元作用计算当前梯度，对重建算符应用配置的截断，再将逆推后的 dual 投影到重建算符的 support。零阈值保留结构性的零系数词，这与上游 PauliSum 在零系数阈值下可以保留零值键的行为一致。正阈值下会丢弃这些词。联合执行的 tracker 同时提供前向边界标记与逆向重建的词数和截断范数。

对照使用 [PauliPropagation.jl v0.9.2 的固定源码](https://github.com/SparqleSim/PauliPropagation.jl/blob/26d7f2d33c0ee986c876727901f7e196b08c55e8/src/gradient.jl) 和 [Julia fixture](../../tests/fixtures/julia/rewind_v0.9.2.json)。原生前向与逆向重建沿用 SDS 的逐门截断规则。现有 [M3 ADR](2026-12-04_m3-forward-parity.md) 记录了上游在 Clifford 和整体对易旋转上的截断快捷路径，涉及这些路径时应比较实际保留集。10 组 fixture 验证了选定调度下的期望值与原生 Rewind 梯度。

以下误差取梯度分量最大绝对差。两比特的四门周期电路使用系数阈值 0.15。Exact 对照使用 Julia 无损 parameter-shift，LocalTruncated 使用相同截断配置。结果随电路和截断路径变化。

| 深度 | Rewind 与 Exact | Rewind 与 LocalTruncated |
|---|---:|---:|
| 2 | 0.030315 | 0.030315 |
| 6 | 0.23348 | 0.29352 |
| 16 | 0.88923 | 0.11794 |
| 32 | 0.63880 | 0.094652 |

Rewind 只公开估计 Jacobian 和 VJP。JVP 使用 Forward AD 的固定掩码链式法则，因此 Rewind 配置拒绝 JVP。

## 审查修订（2026-12-06）

无损和有损原生路径共享参数保留的门分解，旋转与 GlobalPhase 的标量转换在框架拆分广播之后进行。Rewind 支持 Autograd 和 Torch 的反向 VJP。JAX 的设备乘积路径需要原生 JVP，因此拒绝 Rewind 和显式设备乘积的组合。JAX 使用完整估计 Jacobian 的工作流仍可运行，乘积由框架计算。

Julia 对照文件的 schema 2 记录 `julia_native` 和 `sds_normalized`，包括逐步归并/保留词、结构 support、逆向 dual、梯度分量及丢弃范数。局部导数来自独立 Julia gate 调用的固定 mask parameter-shift。精确导数由无损 Julia parameter-shift 给出。单 H 门用例明确保留 Julia 系数截断快捷路径与 SDS 日程的期望值差异。相消后底层浮点归约产生的微小非零余量可能改变丢弃词数，稳定的单门与跨字长 fixture 精确核对计数，混合电路用例核对丢弃范数。C++ 单元测试通过内部观察器检查选定实例的两次扫掠、实际保留集和 dual。`rewind_stats` 属于重建算符，前向边界及工程资源预算由各自的 API 字段报告。
