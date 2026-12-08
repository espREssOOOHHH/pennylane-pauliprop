# M7 固定概率单线噪声

## 决定

首轮按 SDS FR-13 加入退极化和振幅阻尼。两类映射共享单线稀疏 IR。
编译电路时从概率生成三个实数，分别用于 X/Y 缩放、Z 缩放及 Z 到 I 的分支。
从 Kraus 算子 `K` 导出的映射使用 `A → Σ K† A K`。
多线 Pauli 词只替换目标 wire 的因子。概率约定采用
[PennyLane 退极化](https://docs.pennylane.ai/en/stable/code/api/pennylane.DepolarizingChannel.html)
和[振幅阻尼](https://docs.pennylane.ai/en/stable/code/api/pennylane.AmplitudeDamping.html)。

通道和幺正门采用同一逆序传播日程。候选按实际非零系数计数，再归并、截断。
等于零的映射系数不产生结构分支。映射系数非零时保留结构分支，
使某一步 primal 系数为零时仍可传播 tangent 或读取 adjoint。

Forward AD 使用相同映射传播已有方向分量。Cached Reverse 对每个输入 Pauli
枚举其目标分支，并按该分支系数读取目标 dual，因而正确累加振幅阻尼
Z→I 的非对角贡献。该计算无需逆信道。Rewind 的逆向重建要求可逆门，
所以含通道的电路在原生 Rewind 开始前报错。

固定两个通道可用最多两条分支覆盖对角和非对角 PTM。
通用 Kraus 或多线 PTM 需要独立定义稀疏表示、校验及资源计量。
可训练概率还需要对通道映射本身求导，并定义振幅阻尼在概率 1 的导数边界。

PennyLane 0.45.1 只用首条 tape 解析执行配置。对 parameter-shift 和
finite-diff，通过其公开 `expand_transform` 接口在各原始 tape 进入上游
梯度展开前检查可训练槽位。设备内层预处理会再次接收移位 tape，其槽位
默认值可能与原始 tape 不同，因此直接 `Device.execute` 仅执行前向校验。
设备选择 ApproximateRewind 时拒绝含通道的求导请求，避免 `best` 经由
PennyLane 的方法解析静默降级到 parameter-shift。

## 验收

在小规模纠缠电路中与 `default.mixed` 对照前向，梯度与其 backprop 对照。
PennyLane 0.45.1 的振幅阻尼 Kraus 数值实现对根号内加 epsilon，
因此概率 1 的测试使用已知的完全复位态，保持原有数值容差。
CPython 测试同时检验跨 64-bit 边界的 wire 映射、原生导数乘积、
候选上限和工作区上限。C++ 独立验证 Z→I 分支与原有项的精确相消。
