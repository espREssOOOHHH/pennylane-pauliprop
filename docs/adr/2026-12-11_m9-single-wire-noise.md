# M9 固定概率单线噪声

## 决策

按 PennyLane 0.45.1 的通道定义，以概率 `p` 应用 Pauli 翻转算子，其余概率
保持原态。BitFlip 使用 X，PhaseFlip 使用 Z。Heisenberg 对偶保持与翻转算子
对易的因子，将反对易因子乘以 `1 - 2p`。概率为 0、1/2 和 1 时分别对应恒等、
消去反对易因子和翻转其符号。

内核沿用专用单线通道表示，将 X/Y 共用的系数拆为三个独立对角缩放，并保留
已有振幅阻尼的 Z→I 支路。Python 和绑定层各自按操作白名单验证输入。
通道构造只接受 [0, 1] 内的有限实标量概率。白名单复用 M7 的原始 tape 槽位检查。

Forward AD 和 Cached Reverse 复用同一展开及其转置。精确零的映射分支
不耗费候选数。映射系数非零时保留零 primal 的结构支撑。概率为 0 的操作
仍占一个截断步骤。Exact 和 Local 只对旋转参数求导，含通道的 Rewind
求导继续显式拒绝。

通用 PTM 会增加表示和验证成本，五种白名单通道共用独立对角缩放和已有的 Z→I 支路。

## M9b 相位阻尼

PennyLane 的 `PhaseDamping(gamma, wires)` 有两个对角 Kraus 算子，分别为
`diag(1, sqrt(1 - gamma))` 和 `diag(0, sqrt(gamma))`。以其对偶作用到
Pauli 因子后，I、Z 保持原值，X、Y 乘以 `sqrt(1 - gamma)`，没有 Z→I
支路。这保留计算基概率，衰减非对角相干。内点使用 `default.mixed`
对照。完全去相干时使用解析投影结果校验精确零与候选计数。PennyLane
0.45.1 的 Kraus 实现对开方输入加 epsilon，会在该端点留下小量相干。

## 验证依据

C++ 对照有符号 Pauli 映射和跨 limb spectator。Python 对照真实
`default.mixed` QNode、独立固定掩码梯度及实际绑定输入检查。发布前按
SDS T45–T49 记录两平台回归与基准结果。

[PennyLane BitFlip](https://docs.pennylane.ai/en/stable/code/api/pennylane.BitFlip.html) ·
[PennyLane PhaseFlip](https://docs.pennylane.ai/en/stable/code/api/pennylane.PhaseFlip.html) · [PennyLane PhaseDamping](https://docs.pennylane.ai/en/stable/code/api/pennylane.PhaseDamping.html)
