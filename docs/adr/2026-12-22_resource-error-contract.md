# 资源上限错误的显式异常类型与结构化诊断

2026-12-22，开发分支采用；实施 SQF32 v3 P1a 修复计划 Track A，新增验收项 T78，并补充 T12/T31 的异常可诊断性。本文只覆盖资源上限错误；SDS §9 的其余五类显式异常仍待独立实施。

## 背景

SDS §9 要求错误在 bindings 映射为明确 Python 异常，并让公开消息含 gate/tape index 或资源统计，不包含无关用户数据。现状把 C++ `ResourceLimitError` 默认翻译成 `builtins.RuntimeError`，类型不可区分；`max_terms`、梯度词条和 `max_workspace_bytes` 的消息也不含失败位置或累计统计。P1a 复现中，调用方只能匹配文本，且失败时的真实峰值无法从异常获得。

## 决策

1. 保留 `pauliprop::ResourceLimitError : std::runtime_error`。在 nanobind 模块注册同名 Python 异常，基类为 `RuntimeError`，由 `pennylane_pauliprop` 导出。这样新代码可按类型分类，既有捕获 `RuntimeError` 的调用方保持兼容。
2. 保留每条消息的原有前缀，冒号后追加小写 `key=value` 十进制字段。字段只由内部计数、位置、阶段名和字节数组成；不含 wire 标签、Pauli 串、系数或异常参数值。bindings 的追加助手遇到重复键时保留首个值并忽略后续追加，诊断注释不会以新异常覆盖原错误；键按 `=` 前的完整 token 匹配，不做子串探测。键契约为小写 ASCII、数字和下划线。现有路径每个键只追加一层；保留首值分支仅作防御，不表示支持多注释层覆盖。
3. `max_terms` 的字段为 `candidates`、`limit`、`current_terms`、`peak_terms`、`generated_terms`。初始 observable 检查使用 `stage=initial`；门检查使用 `gate_index`、`reverse_index`、`gates`。`gate_index` 是原始序列化门的零基索引，`reverse_index` 是从最后一个门开始的零基反向遍历位置（包含被跳过的 no-op），`gates` 是序列化门总数。`current_terms` 是检查时的当前词数；`peak_terms`、`generated_terms` 是检查前已累计的传播统计，失败候选批次不写入统计。
4. `max_input_contributions` 使用 `contributions`、`limit`，按原始贡献数计量，保留重复和相消项。
5. `max_workspace_bytes` 使用 `requested`、`live`、`limit`。`requested` 是触发失败的分配字节，`live` 是该次分配前已占用的字节。bindings 在外层统一追加 `peak_workspace_bytes`，取 worker 回收后、异常重抛前工作区的实测峰值。默认无上限、无 tracker 且不请求统计时保留 `get_default_resource()` 快路径；设置 `max_workspace_bytes`、请求前向统计、或在微分入口设置 `track_workspace=True` 时才使用 `WorkspaceResource` 计数并报告字节峰值。未计数时字段显式为 `peak_workspace_bytes=unavailable`，不以 `0` 冒充实测值。`track_workspace` 在无上限路径恢复实际作用。`shared_native` 沿用原有共享工作区计数，始终报告字节峰值。
6. `peak_workspace_bytes` 只统计经过该次 `WorkspaceResource` 的原生临时分配；默认分配器拥有的快照/临时对象（例如 `HashPauliSum::snapshot_terms()` 返回的 `std::vector`）、拥有型输出、线程栈、运行库内部开销和进程 RSS 不在其中。它是受跟踪工作区的峰值，不是进程总内存。该字段的类型是整数或字符串哨兵 `unavailable` 的联合，不是始终为整数；消费者做 `int(...)` 前必须先处理哨兵。
7. `max_gradient_terms` 使用 `count`、`limit`、`cached`，并在门步骤追加 `step_index`、`gate_index`、`reverse_index`、`gates` 与 `stage`。`cached = limit - available` 是检查前已占用的预算口径，可能包含保存的 trace、checkpoint、当前 primal/support 或重放时已保留的容量；`count` 是当前检查的结构/tangent 项数。阶段为 `initial`、`reverse_trace`、`checkpoint_replay`、`rewind_forward`、`rewind_undo` 或 `jvp`；内部缺省阶段显式输出 `stage=unspecified`。反向扫描的 `step_index` 等于对应 `reverse_index`；`rewind_undo` 使用原向前门位置。
8. 原生一次调用只处理一条 tape，直接调用时可显式传 `tape_index`，缺省为 0。Python Device 的 `_run_tape_jobs` 将 `product_prefix` 槽与实际 tape 序号按位置传给原生入口，不在 Python 改写异常文本。`measurement_index` 是本次原生调用的零基 observable 序号；概率、方差等逻辑测量会展开成多个原生 observable，因此后者是原生测量位置，不回推到逻辑测量序号。发生在逐测量作用域之外的资源错误（如 shared `prepare_batch` 或并行窗口分配）使用显式哨兵 `measurement_index=unavailable`。

`check_term_limit` 的上下文和 `apply_and_merge` 的位置参数均为必填，避免门级失败缺省落入 `stage=initial`。

公开消息形态示例：

```text
Propagation exceeded max_terms before expansion: candidates=3 limit=2 gate_index=0 reverse_index=1 gates=2 current_terms=2 peak_terms=2 generated_terms=2 measurement_index=0 tape_index=1 peak_workspace_bytes=...
Differentiation exceeded max_gradient_terms: count=2 limit=3 cached=2 step_index=0 gate_index=0 reverse_index=0 gates=1 stage=reverse_trace measurement_index=0 tape_index=0 peak_workspace_bytes=...
Execution exceeded max_workspace_bytes: requested=... live=0 limit=0 measurement_index=0 tape_index=0 peak_workspace_bytes=0
Execution exceeded max_workspace_bytes: requested=16 live=0 limit=0 measurement_index=unavailable tape_index=0 peak_workspace_bytes=0
```

## 映射与失败语义

| C++ 来源 | Python 类型 | 基类 | 状态 |
|---|---|---|---|
| `pauliprop::ResourceLimitError`（传播词条、梯度词条、输入贡献、工作区） | `pennylane_pauliprop.ResourceLimitError` | `RuntimeError` | 本次实施 |
| `InvalidCircuit`、`UnsupportedOperation`、`UnsupportedMeasurement`、`UnsupportedGradient`、`NumericalError` | 尚未建立同名导出 | 由现有内建异常提供兼容行为 | 后续阶段 |

异常仍由原生调用抛出，不返回部分结果。并行窗口按输入顺序报告首个失败测量；所有已启动 worker 在异常翻译前回收。失败调用不写 tracker；同一 Device 调整预算后可重试。带 tracker 的顺序批次只保留失败前已经完成的 tape 记录。`max_terms` 仍限制候选词数，不是内存上限；`max_workspace_bytes` 独立限制实时工作区。

Python Device 的普通 observable 序列化不再重复预检 `max_input_contributions`，由原生 `make_terms` 抛出带 `measurement_index`、`tape_index` 与峰值字段的 `ResourceLimitError`。方差路径需按含 identity 偏置的原始 PauliSentence 检查，保留 Python 预检但同样抛 `ResourceLimitError`；它在尚未进入原生传播时抛出，字段集与原生路径一致：`contributions`、`limit`、该方差首个原生 observable 的 `measurement_index`、批次中的 `tape_index`，以及实际尚未计量的 `peak_workspace_bytes=unavailable`。两种路径均可由 Track B 类型优先分类器识别。

## 备选与取舍

- 只补消息字符串，不注册类型：不采纳。分类器仍需猜测，不能满足 SDS §9 的显式类型要求。
- 注册全部六类异常并重构所有校验点：不在本阶段展开。改动会跨越解析、分解、测量和数值路径，先完成 P1a 直接依赖的资源错误 slice。
- 在异常对象上附加结构化属性：暂不采用。自定义 translator 的跨语言生命周期和测试面更大；当前机器可读的 `key=value` 消息足以支撑分类和诊断。
- 始终启用工作区计数：实测在 Release 构建的多线程路径造成约 2.3–2.4 倍退化，单线程 Sorted 约为 1.78 倍；因此不采纳。默认快路径不计数并显式报告 `unavailable`，设置上限或请求统计时支付计数成本并获得真实工作区峰值。
- Python 侧替换 `tape_index` 文本：不采纳。它把消息字段顺序变成隐式 API，缺标记时还会静默保留错误索引；现由原生入口直接接收实际 tape 序号。

## 验证

TDD 红灯为新增 Python 用例缺 `ResourceLimitError` 导出及 C++ 用例缺结构化字段；实现后覆盖：

- `cpp/tests/test_propagation.cpp`：Hash/Sorted、初始/门级词条上限、输入贡献与工作区字段。
- `cpp/tests/test_gradient.cpp`：梯度门步骤及初始检查的 `count`、`limit`、`cached` 与位置。
- `tests/test_resource_errors.py`：导出与继承、四类上限字段、线程 1/2/4/8 顺序、真实 Device 异常、批量 tape 索引、tracker 失败无记录、同 Device 重试、shared 入口。
- 新增 stage 覆盖：`reverse_trace`、`checkpoint_replay`、`rewind_forward`、`jvp` 由真实入口触发；`rewind_undo` 与 `unspecified` 由 `check_budget` 结构测试覆盖。另覆盖 shared 梯度预算、梯度/shared 输入贡献上限、Hash/Sorted 设备配置、逐测量作用域外哨兵、未跟踪峰值哨兵与消息重复键拒绝。
- 既有资源回归：`tests/test_m5_runtime.py`、`test_device_forward.py`、`test_device_gradients.py`、`test_device_probabilities.py`、`test_device_noise.py`、`test_device_variance.py`、`test_correlated_noise.py`。

数值算法、`PropagationStats` 字段含义、线程确定性、公共调用签名和错误前缀均保持不变。

### 默认路径计数 A/B

2026-12-22 在 macOS 27.2.1 arm64、CPython 3.13.18、PennyLane 0.45.1 下，用 Apple Clang Release wheel 对比 `f0ad232` 基线与两个当前版本。每例先做 4 次预热，再取 21 次样本的中位数；基线/候选按 ABBA 顺序交替 6 次，环境固定 `OMP_NUM_THREADS=1`、`OPENBLAS_NUM_THREADS=1`、`VECLIB_MAXIMUM_THREADS=1`，tracker 均关闭。前向负载为 12 wire、3 层混合 RY/CNOT、16 个 Z 乘积测量；梯度与 VJP 为 8 wire、2 层、8 个测量。

| 负载 | 始终计数 / 基线 | 按需计数最终实现 / 基线 |
|---|---:|---:|
| forward hash t1 | 1.049× | 0.990× |
| forward hash t4 | 2.367× | 0.992× |
| forward sorted t1 | 1.779× | 0.994× |
| forward sorted t4 | 1.710× | 0.997× |
| gradient hash t1 | 1.068× | 1.002× |
| gradient hash t4 | 2.320× | 0.985× |
| VJP hash t1 | 1.078× | 1.004× |
| VJP hash t4 | 2.445× | 0.993× |

最终实现的各例中位数均在基线 ±1.5% 内；该数据支持恢复按需计数，不用于宣称跨机器性能。原始临时结果位于开发机 `/tmp/pp-perf-always-on.jsonl` 与 `/tmp/pp-perf-gated.jsonl`，不属于提交产物。
