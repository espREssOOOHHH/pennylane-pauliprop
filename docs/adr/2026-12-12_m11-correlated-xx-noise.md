# M11 双线相关 XX 翻转

- 日期：2026-12-12
- 立项基线：`develop@2a020e8`

## 用例

为 Bell 奇偶校验及重复纠缠层建模单次双线相关位翻转。准备
`RY(θ)` 与 `CNOT` 后施加该通道，读取两线的 Z 边缘、ZZ 奇偶、
XX 相干项和计算基联合概率。取 `θ=0.4` 使两线边缘极化非零。
配对 XX 翻转保留 ZZ，改变每线的 Z。若以两个独立、具有相同边缘
翻转概率的 BitFlip 代替，单次翻转会衰减 ZZ。这给出了可测区分。

## 接口及稀疏映射

`pennylane_pauliprop.CorrelatedXXFlip(p, wires=[first, second])`
接受两条不同的 wire 和固定实标量 `p∈[0,1]`。
Kraus 矩阵为 `sqrt(1-p) I₄` 与 `sqrt(p) (X⊗X)`，矩阵的
左因子对应第一条 wire。局部 Pauli 顺序为 `II, IX, IY, IZ, XI, …, ZZ`，
第二条 wire 的因子变化最快。标签按设备既有映射变成物理索引，
交换两条 wire 保持 XX 通道本身的作用。

每个输入 Pauli 最多产生一个同词输出。恰有一条 wire 的因子属于
Y/Z 时系数乘以 `1-2p`，其余词保持原系数。严格为零的映射不产生
候选，零 primal 的可达结构保留非零映射。概率 0 仍执行该门的归并
与截断。现有 Exact、Local、Forward AD 和 checkpoint 重放复用该
映射，Rewind 拒绝噪声。训练槽位只支持既有旋转和相位。

## 验证方案

- T55 用独立矩阵共轭检查全部 16 个 Pauli 在概率 0、0.25、0.5、1
  的映射，覆盖反序 wire、跨 limb、Hash/Sorted 及严格零的候选计数。
- T56 对照 `default.mixed` 和独立 `QubitChannel`，检查纠缠电路在通道
  两侧的旋转梯度、联合边缘概率、JVP/VJP 和 checkpoint。
  Local 使用独立固定掩码解析式及阈值稳定区间的有限差分。
- T57 验证非法 wire、非标量或可训练概率、Rewind、未知通道、零概率
  截断及 PMR 失败后同设备重试。
- T58 计量重复 Bell 奇偶校验电路的误差、耗时、RSS、PMR 和候选数。
  在 macOS 与 WSL2 运行原生、Python 和 sanitizer 回归。

## 复现

基准对 2、4、6 wire 的重复纠缠层做前向测量。每组测试概率 0.25 和 0.5，
分别使用 1 和 4 线程。以独立稠密 Kraus 路径生成参考值，在两次预热后
保存七次采样，记录最大绝对误差、时间、PMR 峰值、RSS 高水位和候选数。
RSS 为整个基准进程的高水位，包含 Python 和稠密参考。

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  python -I benchmarks/m11/measure.py --build 'Clang, CMake Release wheel'
```

## 实测

每个平台各完成 12 组配置、84 个稳态样本。与独立稠密参考的最大绝对误差
为 `7.22e-16`。下表为 6 wire、8 层、概率 0.25 的代表性负载。

| 平台 | 线程 | 中位耗时 | 峰值 PMR | 进程峰值 RSS | 非零候选总数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| macOS arm64 | 1 | 50.18 ms | 308.9 KiB | 207.4 MiB | 813,435 |
| macOS arm64 | 4 | 52.54 ms | 1191.4 KiB | 209.5 MiB | 813,435 |
| WSL2 x86_64 | 1 | 98.28 ms | 277.6 KiB | 246.0 MiB | 813,435 |
| WSL2 x86_64 | 4 | 35.25 ms | 1058.7 KiB | 247.3 MiB | 813,435 |

两台机器的原始采样见 [macOS](../../benchmarks/m11/macos.json) 和
[WSL2](../../benchmarks/m11/wsl.json)。

## 独立审计整改

- 在 PennyLane 0.45.1 复现了异构前向 batch 的非法概率广播。
  合法 tape 位于首位时，旧实现接受后一条 tape 的概率数组并展开。
  通道构造现在检查形状，每条原始 tape 在广播展开前再次验证，
  覆盖 tape 工具绕过构造函数替换参数的路径。固定概率保持原有参数
  对象，旋转参数可广播。
- Local oracle 使用跨 limb 的 ZZ 奇偶校验。该可观测量在相关 XX
  通道下保持，又会在独立翻转下衰减，验证了相关性与多段重放。
  另补齐了有符号 Pauli 输出、零 primal 分支计数、跨字宽、
  六种原生微分入口、实际框架微分及预算失败重试。
- T58 先核对输出形状和有限性，拒绝 NaN、Inf 和形状不符。
  每个配置在独立子进程中计量 RSS，自动验证每组七条样本及跨线程的
  输出和候选计数。JSON 使用严格序列化，并记录构建和二进制指纹。

整改后的双平台 Release wheel 每个平台各通过 12 组配置、84 条稳态样本。
相对于独立稠密参考，最大绝对误差为 `7.22e-16`。原始记录包含
1／4 线程样本及已安装二进制、通道和设备模块的 SHA-256。
[macOS 审计复测](../../benchmarks/m11/macos-audit.json) ·
[WSL2 审计复测](../../benchmarks/m11/wsl-audit.json)。
