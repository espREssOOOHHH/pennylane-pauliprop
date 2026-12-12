# M10 Cached Reverse 分段 checkpoint 与重放

- 状态：M10a 和 M10b 已在当前 feature 分支实现并验收。
- 日期：2026-12-12
- full trace 基线：`develop@9d94437`

## 双平台 profiling

使用 [原生基准](../../benchmarks/m10/profile.py) 直接调用 Cached Reverse 的
单测量入口。分别运行 4、8、10 wires 与 32、128、256 个可训练旋转的组合。
Exact 使用无噪、无损传播。Local 在每个旋转后插入概率为 0.08 的
PhaseDamping，并设 `min_abs_coeff=1e-5`。输入为全零态，测量所有 wire 上
Z 的乘积。每组合每种模式预热两次并记录七次采样。

使用 C++20、`-O3 -DNDEBUG`，单线程。macOS 27.2.1 arm64 使用 Apple M4
和 Clang 23.1.6。WSL2 Ubuntu 24.04.5 x86_64 使用 Ryzen 7 6800HS 和 Clang 18.1.3。
分别运行以下命令，原始记录为 [macOS CSV](../../benchmarks/m10/macos-full-trace.csv)
和 [WSL2 CSV](../../benchmarks/m10/wsl-full-trace.csv)。

```sh
# 从仓库根目录提取 M10a 基线头文件
baseline=$(mktemp -d)
git archive 9d94437 cpp/include | tar -xf - -C "$baseline"

# macOS
source scripts/dev-env.sh
python3 benchmarks/m10/profile.py --include "$baseline/cpp/include" > macos-full-trace.csv

# WSL2
python3 benchmarks/m10/profile.py --include "$baseline/cpp/include" --cxx clang++-18 > wsl-full-trace.csv
```

时间取无插桩二进制的稳态中位数。单独在临时头文件中插桩，记录每步
结构 support 峰值、累计 trace 词条和 sweep 时间。逐项弹出 trace 时记录
释放的 PMR 字节，并加上 trace 向量容量，得到传播结束时保留的 trace
字节。用它与调用期间的峰值 PMR 对比。RSS 是每个进程的高水位，含运行库和
分配器开销。插桩前后，各组的期望值、首个梯度、PMR 峰值、primal 峰值和
丢弃词条计数一致。Exact 的期望值和首个梯度通过按 wire 合并旋转的解析对照。

| 10 wires / 256 个旋转 | 活跃门 | 结构 support 峰值 | trace 词条 | macOS 中位数 / PMR / RSS | WSL2 中位数 / PMR / RSS |
| --- | ---: | ---: | ---: | --- | --- |
| Exact | 256 | 1,024 | 505,854 | 56.27 ms / 29.11 MiB / 33.30 MiB | 116.07 ms / 27.43 MiB / 34.78 MiB |
| Local + PhaseDamping | 512 | 1,024 | 767,158 | 83.25 ms / 42.63 MiB / 48.38 MiB | 151.13 ms / 39.89 MiB / 49.17 MiB |

两个负载在两平台的 trace 都占峰值 PMR 的 99% 以上。Exact 的 support
峰值在 32 到 256 个旋转之间保持 1,024，PMR 约增 10 倍。Local 同期约增
8 倍，256 个旋转累计丢弃 11,595 项。插桩测得上述四个平台与负载组合的
传播阶段耗时约占 48%–54%。每门重算一次有可测的余量，具体收益仍须由
T54 实测。本轮覆盖单测量、单线程和一种近似噪声负载，多测量和并行数据
纳入 M10b。

## M10b 实现决策

1. 保留 full trace 为默认路径。新增显式的正整数 `checkpoint_interval`，
   按实际传播的非 no-op 门分段。记录各段起点的原始 gate 索引、
   canonical primal 和结构 support。先实现固定间隔，允许最后一段
   不足一个间隔。空电路不会重放。
2. 从反向扫掠所需的最后一段开始，接管该段起点的 checkpoint，
   按原来的门序和归约顺序重建段内 trace。初始传播和重放共用
   apply/merge、结构支持更新和 truncate 的实现。Local 从重放的
   post-merge primal 重新生成同一 mask，不持久化逐门 mask，也
   不通过门求逆。使用现有 dual gather 处理本段并立即释放段内 trace，
   然后接续上一段。先用间隔 16 和 32 分别测量开销与峰值。
3. checkpoint、段内 trace、dual 和临时缓冲使用同一 tape 的 PMR
   资源。对适用的存活 checkpoint 和段内 trace 词条合计执行
   `max_gradient_terms`，并检查活跃结构 support 与每门候选限制。
   预算失败沿现有异常路径退出，验证失败后的同设备重试。
4. 保持每个测量的 trace 隔离和 VJP 的测量归约顺序与并行窗口。
   JVP 继续使用 Forward AD。开启 checkpoint 的配置与
   Approximate Rewind 互斥。重放使用独立统计对象，逻辑 Tracker
   只计原始传播。另记实际重算的非 no-op 门数。

## 预登记验收

上表两个 10-wire、256-rotation 组合为两平台固定验收负载。每个组合在
每个平台至少有一个预登记间隔（16 或 32）相对同次构建的 full trace
下降至少 25% 峰值 PMR，且稳态中位耗时不超过 2.5 倍。测试报告同时给出
RSS、误差、重算步数、预算失败和超时。其余扫描按 SDS T50–T54 执行，
覆盖结构零、阈值、非幺正 Z→I、跨字宽、多测量、并行窗口与框架路径。
未达到收益验收时，继续使用 full trace。

## M10b 验收实测

用当前 M10b 工作区构建的 Release 扩展，在两平台运行以下命令。

```sh
.venv/bin/python -I benchmarks/m10/checkpoint.py > checkpoint.csv
```

基准从 PennyLane Device 的联合前向与 Jacobian 入口测量，并启用 Tracker。
沿用 M10a 的单测量门序和输入，补扫 16 个训练槽位与 4 个独立测量。
每种配置独立启动进程，在两次预热后保留七个稳态样本。下表耗时为
中位数，PMR 包含整个 tape 的 native 工作区。RSS 为进程高水位，
包括 Python 和 PennyLane。分别保存 [macOS 记录](../../benchmarks/m10/macos-checkpoint.csv)
和 [WSL2 记录](../../benchmarks/m10/wsl-checkpoint.csv)。

| 平台与预登记负载 | full trace | 间隔 16 | 间隔 32 |
| --- | --- | --- | --- |
| macOS Exact | 67.02 ms / 29.11 MiB | 106.41 ms / 3.67 MiB，降低 87.39%，1.59× | 106.17 ms / 4.61 MiB，降低 84.17%，1.58× |
| macOS Local | 94.11 ms / 42.63 MiB | 155.24 ms / 4.51 MiB，降低 89.41%，1.65× | 153.63 ms / 4.81 MiB，降低 88.73%，1.63× |
| WSL2 Exact | 130.76 ms / 27.43 MiB | 218.31 ms / 3.46 MiB，降低 87.39%，1.67× | 220.85 ms / 4.34 MiB，降低 84.16%，1.69× |
| WSL2 Local | 167.33 ms / 39.89 MiB | 277.68 ms / 4.24 MiB，降低 89.38%，1.66× | 278.35 ms / 4.50 MiB，降低 88.71%，1.66× |

间隔 16 和 32 均通过两平台的预登记门槛。每平台的 24 个工作负载均
完成 full trace、间隔 16 和间隔 32，对应样本的期望值及全部梯度按
字节一致。重算步数等于活跃门数乘测量数。性能扫描无预算失败或超时，
预算失败及重试由 T52 独立验证。间隔 32 在 32 门 Exact 用例上形成单段，
其 PMR 峰值接近 full trace。间隔 16 在两平台的 24 个扫描负载均达到
上述 PMR 与时间门槛。

## 独立审计整改

- M10-01：`TraceStep` 只能移动。扩容时也沿原 tape 的 PMR 资源
  转移 primal 和 support，移动构造沿用成员的异常规范。
- M10-02、M10-03：回归覆盖间隔为 1、活跃门数及大于活跃门数的
  PMR 边界。重放失败用例先测量初始传播的峰值，再以该上限成功执行
  初始传播，随后验证 replay 失败时释放全部容量。
- M10-04、M10-06：补齐 Local 多段固定掩码解析对照、阈值相邻浮点值、
  严格零映射、八种原生宽度、全 no-op tape、含噪 Torch/JAX、跨 limb
  混合概率 QNode 和固定参数广播。
- M10-05：性能脚本校验每组七条样本，计算 median、MAD、峰值 PMR 和
  RSS。增加四测量的 1／4 线程对照，按同线程 full trace 计算比值，
  自动验收预登记门槛，并记录实际安装的 native 二进制哈希。
- M10-07、M10-08：区分各类预算的适用范围。多个独立预算同时超限
  时，错误优先级不参与 API 契约。README 和 SDS 记录用户配置、
  单段及间隔 1 的内存边界和按 native observable 累计的重放计数。

整改后的实测可用同一脚本复现。填写构建来源、编译器及 Release flags
即可同时保存原始样本和汇总。

```sh
.venv/bin/python -I benchmarks/m10/checkpoint.py \
  --build 'M10 review, Clang, CMake Release -O3 -DNDEBUG' \
  --summary review-summary.json > review-checkpoint.csv
```

两平台各完成 28 个 workload、三种策略和 588 条正式样本。所有数值输出
与单线程 full trace 逐字节一致。预登记负载中，峰值 PMR 降低
84.16%–89.41%，中位耗时为同平台 full trace 的 1.61–1.65 倍。
四测量的 1／4 线程样本及构建标识见
[macOS 样本](../../benchmarks/m10/macos-review-checkpoint.csv)、
[macOS 汇总](../../benchmarks/m10/macos-review-summary.json)、
[WSL2 样本](../../benchmarks/m10/wsl-review-checkpoint.csv)和
[WSL2 汇总](../../benchmarks/m10/wsl-review-summary.json)。
