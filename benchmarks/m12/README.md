# M12 Butterfly-A 配对测量

以本机 q4multi 的 CH-SIMS v2 训练脚本为准。两个平台各自运行原有
PauliProp v0.0.6 与开发 wheel，每例一个进程，不比较平台间绝对时间。
开发分支的包元数据仍是 0.0.4，只有 mode=joint 是本次工作区。
基线使用 q4multi 的 SharedExpectations，不使用逐样本 M11 作分母。

## 复现

运行环境需要 Python 3.12、PennyLane 0.45.1、CPU 可执行的 Torch、
scikit-learn 和原有 q4multi 依赖。使用已安装 v0.0.6 的基线环境，
将 M12 wheel 用 pip install --no-deps --target 安装到独立空目录。
指定可信本地数据目录。每个平台单独冻结数据，不将输入、参数或梯度上传。

```sh
export PYTHONPATH=/path/to/q4multi
export Q4MULTI_DATA_ROOT=/path/to/datasets
export M12_TARGET=/path/to/installed-development-wheel
private_dir=$(mktemp -d)
python benchmarks/m12/freeze.py "$private_dir/batch.pt"
sh benchmarks/m12/matrix.sh "$(command -v python)" "$private_dir" > paired.jsonl
python benchmarks/m12/report.py paired.jsonl
```

- 加权采样器 seed 42，取第一批 32 个样本。B=1/8 使用同一批已补齐张量的前几行。
  原始 q4multi 脚本未修改。保留三路编码器、融合头、混合损失、梯度裁剪及 AdamW。
  16 线、16 参数、48 个 Z/X/Y 期望，H 后 RY，应用原预算 1200 万梯度项及 2 GiB PMR。
- 初始化 seed 42。每次恢复同一模型和初始优化器状态，随机训练 seed 61。
  Torch、OpenBLAS、MKL 与 OpenMP 均请求单线程。设备测量线程为 1 或 4。
  计时覆盖 train_step，含经典网络、Torch 桥接、反向、优化器更新和 loss 标量读取。
  不计模型复位、构造优化器、数据加载或保存参考结果。
- 分项输入取最后一轮实际 angles 与上游权重，恢复初始后缀。forward、input、
  weight、backward 为单独测量的数值 API 路径（秒），不包含经典网络。
  shift 的 input 包含生成 2BN 组偏移、一次 shared_forward 和结果收缩；
  backward 执行 weight 再 input。joint 的 input 不建 trace，backward 一次联合反向。
  不能用分项中位数之和替代整步时间。每个计时区间预热两次再取七次。
- 误差字段为最大绝对误差与相对 L2（参考范数为零时为 null）。配对检查首个
  重置步骤的输出、loss、dx、dw、全部参数梯度和更新后参数，atol=1e-10、
  rtol=1e-9。每次运行覆盖私有目录中的参考数组，JSONL 只留汇总和输入指纹。
- propagations、replay、pmr 来自最后一次完整训练步骤的 Tracker history。
  PMR 为每次调用的字节数，进程高水位 rss 包括 Python、模型和比较数组，
  macOS 为字节，Linux 为 KiB。它们不能直接相减推算内核开销。
  B=32 的旧路径在一次调用中处理 1024 组偏移，未发生 1024 次独立传播。
- 实验运行于共享开发机，可能有后台负载。不同平台 Torch 版本和随机实现不同，
  只要求平台内部一对输入指纹相同。候选目标沿用 ADR，不据结果调低目标。

## 来源记录

基线 develop@ffaeec597b133a7b9f367a2836d4de7daeefb3c349d9eab1049c8ee03fd41ca7 加未提交 M12 工作区。
两套训练环境均通过 scikit-build-core 默认 Release 构建，未启用 fast-math。
macOS 27.2.1 Apple M4 16 GiB，Clang 23.1.6；WSL2 Linux 5.10.102.1，
Ryzen 7 6800HS，16 逻辑 CPU、约 15 GiB，Clang 18.1.3，关闭 CMake C++ 模块扫描。
依赖版本随样本记录。不同构建的 SHA-256 如下。

| 产物 | SHA-256 |
|---|---|
| macOS CPython 3.12 开发 wheel | f216c56022ceef2279a1d40e870386c62e623f72edb9258793b84c7fae6adc31 |
| WSL2 CPython 3.12 开发 wheel | 0ae19e41021c235576e990c4d274b4511071539b85b9ac45b2a0d106eb464534 |
| macOS batch.pt | 1530332a6c69ae50d3f05273a63371115f55a4b54e2b647902afbef733c8483f |
| WSL2 batch.pt | 10044b617e9fe0faa7b7e2f0b2d1e1a351b846d7a22d257ba6d0de1b55d481fe |
| q4multi/shared.py | f0696f4edc731b18244e597f6c23bc3439474a050923c8006dd6ea94dc7f8e14 |
| q4multi/quantum.py | 4e8e6a332e317fc02ec14e84d74d744d5530d278da4ad2faecacad66195df253 |
| q4multi/train.py | 4e4db86e3fb9f123efe049c69ac8d03faf15d1fdb345feeb7ba127ce39640481 |

## 2026-12-14 结果

[macOS 原始记录](macos.jsonl)与 [WSL2 原始记录](wsl.jsonl) 各 24 行。
以下为 B=32，旧路径中位数除以新路径中位数。K 为 checkpoint 间隔。

| 平台 | 线程 | K | 输入 VJP | 量子反向 | 完整 step |
|---|---:|---|---:|---:|---:|
| macOS | 1 | full | 3.197 | 2.547 | 0.995 |
| macOS | 1 | 16 | 3.616 | 2.177 | 0.999 |
| macOS | 4 | full | 2.365 | 2.166 | 1.045 |
| macOS | 4 | 16 | 2.235 | 1.830 | 0.994 |
| WSL2 | 1 | full | 6.047 | 3.200 | 1.012 |
| WSL2 | 1 | 16 | 5.196 | 3.380 | 1.002 |
| WSL2 | 4 | full | 3.500 | 4.086 | 0.991 |
| WSL2 | 4 | 16 | 3.446 | 3.135 | 1.022 |

B=32、单线程、full trace 的旧量子反向分别为 6.481 和 21.891 ms，
整步分别为 1675.166 和 7122.499 ms。分项为独立计时，数量级表明单独消除
量子反向开销难以达到 1.5× 整步目标。下一步应分解经典网络的前向、反向与
优化器开销。小批量收益不稳定，WSL2 单样本单线程 full 的 input 比值仅 0.952。
T72 候选目标并未全面满足。原始记录仅覆盖本次 Butterfly-A CPU 场景。

## CR 后的验证与剖析

历史矩阵仅按原始文件 SHA-256 识别，保留其数据，不能据此签发新验收结论。
新版报告拒绝缺项、错误身份、非有限值、非正计时、错误计数和超出逐元素
容差的结果。运行失败或中断导致的残缺矩阵也会失败。计时达标数与证据校验分开。
新增记录保存已加载扩展、批次、初始模型、槽位、上游梯度及脚本的 SHA-256。
检查六组数组的形状、最大绝对误差、相对 L2 和最大逐元素归一化误差。
归一化分母为 1e-10 + 1e-9 × abs(reference)。

[macOS 单组复测](profile-macos.jsonl) 是 B32、单线程、full 的诊断样本，不计入历史矩阵。
开发 wheel SHA-256 为 67a544a9484da6bbd6e0780a3b472bbb61d88802f4dd9d44da98c0cb16eb8eef。
分别给 step.py 的 shift、joint 传入 --profile，在计时结束后用相同种子另跑一次
cProfile，原始 prof 文件留在私有目录。下表单位为毫秒。嵌套区间不能相加。

| 区间 | Shift | Joint |
|---|---:|---:|
| 七次完整 step 中位数 | 1717.06 | 1646.17 |
| 七次独立量子反向中位数 | 6.46 | 2.46 |
| 单次 profile 总时间 | 1679.87 | 1644.77 |
| 模型 forward | 99.99 | 92.57 |
| Tensor.backward | 1575.24 | 1547.41 |
| 其中量子桥接 backward | 7.87 | 3.22 |
| optimizer wrapper | 2.43 | 2.55 |

本组完整 step 约 1.043×。量子桥接只占反向的一小部分，不能把整步差额全部
归因于内核。下一步用 Torch 算子级 profiler 分解其余反向时间。本次保留实验接口，
不修改 q4multi 默认路径，不下调 T72 原目标。
