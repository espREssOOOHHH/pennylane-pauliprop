# 当前进度

更新：2026-12-14（Asia/Shanghai）。唯一设计契约：[SDS](docs/SDS.md)；开发规则：[AGENTS](AGENTS.md)。M0–M11 已发布，v0.0.6 提供 M11.5 实验接口。当前设计文档版本为 `0.2.0-draft`。

## 阶段与待验收

| 阶段 | 当前状态 | 出口与剩余工作 |
|---|---|---|
| M0–M1 | 已完成 | T01–T06；代数、存储、Julia 参考环境、工具链 |
| M2 | 已验收并合入 develop | T07–T15 的 C++ 部分；完整 JSON 驱动逐门及全电路 oracle、多种子差分、基础 benchmark；Linux/macOS quality 与 Linux ASan/UBSan 远端 CI 通过 |
| M3 | 已完成并纳入 v0.0.1 发布基线 | 插件隔离 wheel 安装、动态/固定 wires、随机 2/4/8/12 wire QNode、受控门及 adjoint 分解、广播前向、梯度 transform、有损策略、tracker 和完整 VQE 示例均已覆盖；广播参数 Jacobian 仍受 PennyLane 0.45.1 transform 限制 |
| M4 | 已通过本地与远端验收并合入 develop | T21–T31，原生一阶微分及 Julia Rewind 数值对照 |
| M5 | 已完成最终复审整改 | T32–T34。原生工作区预算、全路径字宽派发、固定顺序并行 VJP、tape 与候选块并行及可复现基准已就绪 |
| M6 | 已完成发布候选及审查整改 | T35–T36。已实现候选构建、隔离 wheel 检查、许可和双语能力说明。候选矩阵及验收结果见 M6 记录 |
| M7 | 独立审查整改完成 | T37–T39。退极化、振幅阻尼、对旋转参数的一阶微分和资源边界 |
| M8 | 审查整改完成并合入 develop | T40–T44。1–8 wire 计算基概率及一阶梯度；固定系数 Pauli 和的解析方差 |
| v0.0.2 | 已发布 | [GitHub Release](https://github.com/espREssOOOHHH/pennylane-pauliprop/releases/tag/v0.0.2) 含 6 个正式 wheel、源码与校验清单；[发布 CI](https://github.com/espREssOOOHHH/pennylane-pauliprop/actions/runs/48264785857) 通过 |
| M9 | M9a、M9b 均已实现 | BitFlip、PhaseFlip、PhaseDamping 的 T45–T49 两平台本地验证见下文；[合并门禁运行记录](https://github.com/espREssOOOHHH/pennylane-pauliprop/actions?query=branch%3Afeature%2F20261211-m9a-pauli-flips) |
| v0.0.3 | 标签已触发发布流程 | `main@a6c5855`。首次运行遇到 macOS runner 分配失败，第二次候选包已上传但同任务回读找不到产物。两个索引上传均跳过，[运行记录](https://github.com/espREssOOOHHH/pennylane-pauliprop/actions/runs/48789509424)。 |
| v0.0.4 | 已发布 | 标签指向 `89e0843`。[发布 CI](https://github.com/espREssOOOHHH/pennylane-pauliprop/actions/runs/48797034288) 重跑通过，[TestPyPI](https://test.pypi.org/project/pennylane-pauliprop/0.0.4/)、[PyPI](https://pypi.org/project/pennylane-pauliprop/0.0.4/) 和 [GitHub Release](https://github.com/espREssOOOHHH/pennylane-pauliprop/releases/tag/v0.0.4) 均可获取。 |
| M10 | 开发与独立审计整改完成 | 本机与 WSL2 通过 T50–T54。预登记 Exact 和 Local 负载的间隔 16、32 均达标。见 [M10 ADR](docs/adr/2026-12-12_m10-checkpoint-recompute.md)。 |
| M11 | Feature 分支完成 T55–T58 验证及审计整改 | 双线固定概率 CorrelatedXXFlip。用例、接口及基准见 [M11 ADR](docs/adr/2026-12-12_m11-correlated-xx-noise.md)。 |
| M11.5 | a–c 初版，本机与 WSL2 已跑合成回归 | [ADR](docs/adr/2026-12-13_m11.5-product-state-shared-batch-vjp.md)。真实基线与 d 阶段待验收。 |
| M12 | a/b/c 实验实现，e 已跑本地双平台 | [ADR](docs/adr/2026-12-13_m12-native-input-vjp.md)，[真实训练配对](benchmarks/m12/README.md)。T71 延期，T72 性能未达全目标，T73 feature CI 已通过。 |
| M13 | 设计准备，尚未实现 | [ADR](docs/adr/2026-12-14_m13-shared-execution-reuse.md)。先做 FR-17a / T74，FR-17b/c 与 T75–T77 尚未启用，FR-17d 仅预研。 |

`max_terms` 限制 canonical 初始项及每门非零预归并候选；`max_input_contributions` 限制原始 observable 项（含重复）。`max_workspace_bytes` 自 M5 起限制每条 tape 的实时原生工作区分配。近似截断依序列化门日程执行；Identity/GlobalPhase 跳过，零角度和全 I rotation 以及零概率通道仍触发归并与截断。详情见 [资源与日程 ADR](docs/adr/2026-12-02_m2-resource-schedule.md) 和 [M7 噪声 ADR](docs/adr/2026-12-08_m7-single-wire-noise.md)。

## 最新验证

M2 被测源码提交为 `e80572d`；完整质量检查在提交前同内容工作区执行，提交后源码未修改。M3 首个 Device 执行切片源码提交为 `9ce940e`；本地完整门禁在提交前同内容工作区通过，提交后源码未改。环境：macOS 27.2.1 arm64；Homebrew LLVM 23.1.6（完整检查）、Apple Clang 21.0.0（独立 core/sanitizer）、CMake 4.5.1、Ninja 1.13.2、Catch2 3.16.1、Python 3.13.18、uv 0.11.24、PennyLane 0.45.1。

| 检查 | 本轮结果 |
|---|---|
| `cmake --preset core-test && cmake --build --preset core-test && ctest --preset core-test` | 42/42，通过（工作区） |
| `source scripts/dev-env.sh && ./scripts/check.sh` | 通过：42/42 CTest、本轮测试数见下方最新记录、Ruff、clang-format、clang-tidy、Release benchmark build/smoke |
| `./scripts/check-core.sh core-test-sanitized` | 42/42，通过；无 sanitizer 报告 |
| Release benchmark build/smoke + fixture generator lint/drift | 通过；脚本与 benchmark 纳入格式和静态检查，生成数据与 JSON 一致 |
| M2 [CI 46822290193](https://github.com/espREssOOOHHH/pennylane-pauliprop/actions/runs/46822290193) | `18d9986` 的 Linux x86_64/macOS arm64 quality 与 Linux ASan/UBSan 三项成功 |
| M3 [CI 46823754651](https://github.com/espREssOOOHHH/pennylane-pauliprop/actions/runs/46823754651) | `9ce940e` 的 Linux x86_64/macOS arm64 quality 与 Linux ASan/UBSan 三项成功 |

## 仓库管理与参考

main/develop 的 PR、必需 CI 和审查保护仍待管理员配置；不可描述为已启用。M0–M3 已同步到 develop，后续功能继续在 feature 开发并使用 SSH 推送。上游 Julia 环境固定 PauliPropagation.jl v0.9.2；fixture 来源与重现命令见 [reference/julia/README](reference/julia/README.md)。旧的逐次验证、机器临时路径和诊断见 [M2 历史记录](docs/research/2026-12-02_m2-history.md)。

## M3 审查整改（2026-12-02）

本轮被测源码提交为 `6ab8f1e`；完整本地检查在提交前同内容工作区执行，提交后源码未变。审查意见 46–54 的处置见 [M3 边界 ADR](docs/adr/2026-12-02_m3-review-boundaries.md)。

| 验收 ID | 当前实现/测试 | 剩余限制 |
|---|---|---|
| T09 | 2/4/8/12 wire 结构化和固定种子混合门 QNode 与 default.qubit 对照；C++ Julia/密集 oracle 保持通过 | 更广随机矩阵可作为后续强化 |
| T15 | 多测量、异构 tape batch、固定系数 Hamiltonian 独立传播；采样等显式拒绝 | 生产 batch 性能未优化 |
| T16 | 插件发现、设备构造、native 调用和隔离环境 wheel 安装执行通过 | 发布平台矩阵属 M6 |
| T17 | RX/RY/RZ、Clifford、BasisState、Rot/PhaseShift/T/SX/CRX/CRY/CRZ/Toffoli/CSWAP 受限分解、动态/固定 wires、广播前向、空 batch/零测量；tracker 记录批次和每测量 Pauli stats | 更广门表可作为后续扩展 |
| T18 | Rot 非线性共享参数的 best/shift/finite-diff 梯度、T/SX 与受控/三线复合门 adjoint、CRX/CRY/CRZ parameter-shift 对照、损失有限差分日程测试 | 广播参数 Jacobian 由 PennyLane 0.45.1 transform 抛 NotImplementedError；原生梯度属 M4 |
| T19 | 训练 observable 系数、未知 wires、噪声/MCM、state/sample/counts/variance/density、有限 shots、低层配置负例 | 更多边界矩阵可扩充 |
| T20 | 固定系数两 wire VQE smoke，能量及梯度对照 default.qubit；`max_weight` 有损梯度策略回归测试；`examples/vqe.py` 十步能量下降 | 性能基线仍待后续强化 |

| 检查 | 本轮状态 |
|---|---|
| `source scripts/dev-env.sh && ./scripts/check.sh` | 本轮改动后 42/42 CTest、75/75 pytest、VQE 示例、Ruff、clang-format、clang-tidy、native 重建及 Release benchmark smoke 通过 |
| `uv build --wheel` 与临时隔离 venv 安装/插件发现/QNode/tracker smoke | 最终 C++ 统计绑定版本通过，macOS arm64 CPython 3.13 |
| [CI 47054300947](https://github.com/espREssOOOHHH/pennylane-pauliprop/actions/runs/47054300947) | `892282c` 的 Linux x86_64/macOS arm64 quality 与 Linux ASan/UBSan 三项成功 |

## 第五轮 M3 审查整改（2026-12-04）

- 55、57、58：在原始 tape 配置入口校验可训练槽位、支持的操作及测量、shots 和梯度配置。PennyLane 0.45.1 的批次配置钩子只收到首个 tape，其他原始 tape 由低层调用者逐条预检。测试见 `tests/test_device_forward.py`，包括实际发生截断的 CRY/RY 有限差分步长对照。
- 56：接入原生 PauliRot、MultiRZ、IsingXX/YY/ZZ 和 U1/U2/U3 分解，对照 default.qubit 验证。
- 59–64：修复原生空测量与 no-op 校验、无 observable 的期望测量错误，明确 tracker 和资源限制计量，补充非退化回归。GIL 与更广兼容矩阵仍待后续阶段。
- 本地验证：基于 `1b052fe` 加本节对应改动的工作区，macOS arm64、LLVM 23.1.6、Python 3.13.18、PennyLane 0.45.1。完整 `./scripts/check.sh` 通过，42 项 CTest、109 项 pytest、静态检查、VQE 和 Release benchmark smoke。远端 CI 待验证。

## M3 前向对照（2026-12-04）

| 验收 ID | 本轮覆盖 |
|---|---|
| T01–T04 | C++ 读取 Julia 的 16 项单线和 4 项跨字 Pauli 乘积。设备测试检查非排序 wire 标签、BasisState 与 512-wire 稀疏输入 |
| T07–T15 | 203 个 Julia 前向用例、1,376 个逆序步骤。Hash 和 Sorted 逐门核对归并、掩码、保留项、期望、丢弃计数和范数，另查整条电路与误差界 |
| T14–T20 | Python 通过真实 native 扩展复用 Julia 电路，验证独立测量、异构 batch、广播和 tracker。复合门及 adjoint 用原始门的 default.qubit 正向结果和独立密集截断对照，有限差分检查独立扰动的门日程 |

Julia 1.12.7 / PauliPropagation.jl v0.9.2 双次导出字节一致，生成数据 drift check 通过。精确和有损模式使用显式阈值与权重。两处实测的 Julia 原生快捷路径差异见 [M3 前向对照 ADR](docs/adr/2026-12-04_m3-forward-parity.md)。原生梯度与其他 Julia 存储后端仍属后续阶段。

本轮验证基于 `37df2bb` 加本节变更的工作区。macOS arm64、Homebrew LLVM 23.1.6、Python 3.13.18、PennyLane 0.45.1 下，`./scripts/check.sh` 通过 43 项 CTest、218 项 pytest、静态检查、VQE 和 Release benchmark 冒烟。Apple Clang 21.0.0 下，`./scripts/check-core.sh core-test-sanitized` 通过 43 项 CTest，无 ASan/UBSan 报告。

## 版本交接（2026-12-04）

- 双语文档和 v0.0.1 版本基线已同步到 `develop`（`ea1cece`）。`main` 的 [v0.0.1 Release](https://github.com/espREssOOOHHH/pennylane-pauliprop/releases/tag/v0.0.1) 指向发布提交 `a2b0349`，附带源码包和 macOS arm64 wheel。
- 发布 wheel 在 macOS arm64 / CPython 3.12 独立环境中通过 218 项 pytest、版本一致性和 README QNode 检查。
- feature 的 v0.0.2 从 M3 基线开始，版本升级后本地 218 项 pytest 通过。M4 验收见下节。

## M4 原生一阶微分（2026-12-05）

| 验收 ID | 实现与测试 |
|---|---|
| T21–T22 | C++/Python 分别覆盖零角度的零 primal 与非零导数、多门系数相消后的反向 support |
| T23–T24 | 固定种子方向与多测量，Forward AD、Cached Reverse、独立 default.qubit Jacobian 及 JVP/VJP 对偶恒等式，含零 cotangent |
| T25 | 系数与权重截断、结构零词、固定掩码的中央差分、阈值等号及边界诊断；验证每项测量保持独立截断 |
| T26–T28 | 固定 PauliPropagation.jl v0.9.2 的 10 组 Rewind 对照，记录 2/6/16/32 门误差曲线；覆盖 JVP、噪声及语义配置拒绝，联合执行与逆向诊断 |
| T29 | Autograd 的共享参数与可微复合门分解、稀疏 trainable slots、广播参数 Jacobian |
| T30 | Autograd、Torch 2.15.0、JAX/JAXlib 0.7.1 非 JIT 的一阶 grad/Jacobian smoke |
| T31 | PennyLane 0.45.1 单 tape 与 batch、空参数与空测量、配置标志、联合执行、tracker、异常输入和缓存词条上限 |

测试入口为 `cpp/tests/test_gradient.cpp` 和 `tests/test_device_gradients.py`。语义与结果见 [M4 微分 ADR](docs/adr/2026-12-05_m4-native-gradients.md)。被测基线为 `ffab7e7` 加本节对应 feature 工作区。环境为 macOS 27.2.1 arm64、LLVM 23.1.6、CPython 3.13.18、PennyLane 0.45.1。

| 检查 | 本轮结果 |
|---|---|
| `source scripts/dev-env.sh && ./scripts/check.sh` | 46 CTest、243 pytest、Ruff、clang-format、clang-tidy、VQE 和 Release benchmark 冒烟通过；默认环境跳过两个可选框架用例 |
| `./scripts/check-core.sh core-test-sanitized` | 46 CTest 通过，无 ASan/UBSan 报告 |
| Julia 1.12.7 与 PauliPropagation.jl 0.9.2 | 两次运行 `reference/julia/export_gradients.jl`，与仓库 fixture 字节一致 |
| 双语 README 示例 | 期望值和原生梯度均通过 |
| 独立环境运行 `python -m pytest -q` | 245/245 通过，含 Torch 2.15.0 和 [PennyLane 0.45.1 指定的 JAX/JAXlib 0.7.1](https://docs.pennylane.ai/en/stable/introduction/interfaces/jax.html) |

上一轮 [CI 47516484524](https://github.com/espREssOOOHHH/pennylane-pauliprop/actions/runs/47516484524) 的 macOS quality 与 Linux ASan/UBSan 通过。Linux quality 的 LLVM 18 将 Catch2 展开的等式断言误报为链式比较。本轮沿用已有测试的括号写法消除误报，原有断言表达式与覆盖范围保持一致。

## M4 第二轮验收（2026-12-06）

以审查快照 `61610ba` 加本节关联的整改工作区为本地验证对象；上次 [CI 47531528940](https://github.com/espREssOOOHHH/pennylane-pauliprop/actions/runs/47531528940) 的 Linux/macOS quality 与 Linux ASan/UBSan 三项通过。

| 评论 / 验收 | 整改与验证入口 |
|---|---|
| 72–74 / T29–T31 | 参数保留的门分解，序列化时校验角度。真实 PennyLane 批次与低层形状、复合门与伴随、广播和共享参数回归见 `tests/test_device_gradients.py`。JAX 的 Rewind 设备乘积路径在配置时拒绝，保留完整估计 Jacobian 路径和 Autograd/Torch 原生 VJP |
| 75、78 / T26–T28 | 锁定 Julia 的 18 组 fixture，记录 upstream native 与 SDS-normalized、局部与精确梯度、归并/保留掩码、逆向 dual 和诊断。C++ 内部两趟观察器验证选定的逆向 support。fixture 检查 Project/Manifest/exporter 哈希、安装源码树和重导出漂移 |
| 76–77 / T21–T25 | JVP 限制不同 tangent 键数，补资源与数值边界回归，包括零 cotangent、相消共享参数、阈值相邻浮点值、64 位字边界和 512 wires |
| 79–80 / T31 | 书面明确前向边界、逆向重建指标和部分批次 tracker 行为，拒绝无效每次调用资源覆盖 |

macOS 27.2.1 arm64 本地验证使用 LLVM 23.1.6、CPython 3.13.18、PennyLane 0.45.1。常规环境通过 291 项 Python 测试，9 项可选框架用例由独立 wheel 环境覆盖。macOS arm64 wheel 的 300 项 Python 测试全部通过，含 Torch 2.15.0、JAX/JAXlib 0.7.1。核心 ASan/UBSan 通过 47 项。Julia 1.12.7 与 PauliPropagation.jl 0.9.2 的两次导出与仓库 fixture 字节一致。

## M5 前向与测量并行（2026-12-06）

本轮在 `feature/20261206-m5-performance` 上从 `a2bffda` 开始。基线 [develop CI 47604687540](https://github.com/espREssOOOHHH/pennylane-pauliprop/actions/runs/47604687540) 三项均通过。设计见 [M5 ADR](docs/adr/2026-12-06_m5-serial-and-measurement-runtime.md)。

| 验收 | 本轮覆盖 |
|---|---|
| T32 | C++ 现有 Julia fixture 对照 Hash 和 Sorted，新增 C++ 原子批量归并、1/2/4/8 线程顺序与异常回归。Python 在两种前向后端上重复验证线程配置，测试 1–512 wires 的宽度边界、Jacobian 和错误后恢复 |
| T33 | macOS arm64、Apple Clang 21.0.0 下独立 core ASan/UBSan、TSan 各通过 49 项。Python 并发测试覆盖原生 GIL 释放路径的独立调用、结果所有权和异常翻译 |
| T34 | Release 下输出单门 Hash/Sorted 对照和 40 组 PennyLane forward/Jacobian 配置的原始 JSON/CSV。各配置的结果与同语义串行参考一致 |

macOS 27.2.1 arm64、Homebrew LLVM 23.1.6 和 CPython 3.13.18 下，`./scripts/check.sh` 通过 49 项 CTest、312 项 pytest、Ruff、clang-format、clang-tidy、VQE 和 Release benchmark 冒烟。隔离 Release wheel 通过 321 项 pytest，含 Torch 2.15.0 与 JAX/JAXlib 0.7.1。

Apple Clang 21.0.0，16-wire H 门，前后版本各五次 Release 采样中位数，单位 ms。

| 前向后端 | 2,000 项 M4 → M5 | 4,000 项 | 8,000 项 | 16,000 项 |
|---|---:|---:|---:|---:|
| Hash | 0.764 → 0.548 | 1.561 → 1.123 | 3.213 → 2.318 | 6.897 → 5.019 |
| Sorted | 6.949 → 0.210 | 27.656 → 0.377 | 108.936 → 0.920 | 431.491 → 1.810 |

PennyLane 的 65-wire 混合电路、16 个测量，1/2/4/8 线程 Jacobian 中位数分别为 53.67/37.90/31.78/26.07 ms。16-wire Clifford 纯前向 Hash 案例的单线程耗时最低。原始数据位于构建目录 `build/m5`，重跑方法见 [benchmark README](benchmarks/README.md)。当前样本用于本机基线，跨平台和跨模拟器性能仍待测量。

首轮 [CI 47609021282](https://github.com/espREssOOOHHH/pennylane-pauliprop/actions/runs/47609021282) 的 macOS 15 runner 使用 LLVM 18，其 libc++ 缺少 `std::jthread`。兼容修复使用拥有型作用域对象回收 `std::thread`，保留线程启动失败和模拟异常时的回收保证。

## M5 最终实现与基准（2026-12-06）

以 `7891ea5` 为基线，完成每 tape 原生工作区的受限分配器与 Tracker 峰值、Hash 微分字长派发、VJP 有界窗口和缓存释放。并行按独立 tape、测量或大型前向候选块选一个层级。详见 [运行实现 ADR](docs/adr/2026-12-06_m5-serial-and-measurement-runtime.md)。

| 验收 | 本轮结果 |
|---|---|
| T32 | Hash/Sorted、1/2/4/8 线程、多 tape 与大单测量候选块，Jacobian/JVP/VJP 的数值与输出顺序通过。固定顺序 VJP 覆盖 Exact、LocalTruncated 和 ApproximateRewind。跨 64/128/256-bit 容量分界的窄字长微分覆盖工作区变化。 |
| T33 | 测试覆盖字节预算恰好达到实测峰值、少一个字节拒绝、分配回收、并发错误后可重试、GIL 释放路径与异常顺序。49 项基线增加至 51 项 CTest，ASan/UBSan 和 TSan 各 51 项通过。隔离 wheel 含 Autograd、Torch 2.15.0 与 JAX/JAXlib 0.7.1 的 347 项 pytest 全部通过。 |
| T34 | 98 组 Release 配置均完成。包括小宽度 `default.qubit`、两种前向后端、无损与有损梯度、每 tape 的原生工作区峰值和进程 RSS。匹配基准的最大绝对数值差为 1.67e-16。Julia 1.12.7 / PauliPropagation.jl v0.9.2 完成四种 Hadamard 规模的首次调用、预热与稳态采样，输出值逐项验证。 |

本地环境为 macOS 27.2.1 arm64、Homebrew LLVM 23.1.6、CPython 3.13.18、PennyLane 0.45.1。通过 `./scripts/check.sh` 的 51 项 CTest、338 项默认 pytest、静态检查、VQE 与 Release 冒烟。独立 core sanitizer 使用 Apple Clang 21.0.0。实测基于本节代码内容的工作区，远端验证以审查提交对应 CI 为准。

65-wire 混合电路含 16 个测量，Exact VJP 在 1/2/4/8 线程的本机中位数为 33.10/23.87/16.28/12.47 ms。线程数增加时，实测工作区峰值也受各测量重叠影响。原始数据为 `build/m5/runtime-final.json`、`build/m5/runtime-final.csv` 和 `build/m5/julia-forward.csv`。


## M5 独立审查整改（2026-12-06）

审查基线为 `853ac0d`，M4 对照为 `a2bffda`。审查基线的 [CI 47610855793](https://github.com/espREssOOOHHH/pennylane-pauliprop/actions/runs/47610855793) 在 Linux/macOS Quality 和 Linux ASan/UBSan 均通过。整改覆盖 M5-01 至 M5-09，原生传播和微分架构沿用审查基线。

| 验收 | 审查整改与复现 |
|---|---|
| T32 | 两种候选后端在 1/2/4/8 线程下重复对照最终词、系数、期望和全部统计，涵盖跨块相消以及 Sorted 的普通与 Tracker 路径。C++ 和实际 Device 按 1/64/65/128/129/256/257/512 wires 对照通用八 limb 路径，覆盖 Jacobian、JVP 和独立掩码 VJP。 |
| T33 | 测量、候选块及 VJP 覆盖工作区超限和同一资源或 Device 上的重试。有余量时验证并行峰值在预算内。Python 测试直接调用前向和梯度原生绑定，在一个调用进行时完成另一个原生调用，再检验返回值生命周期。支持的平台可运行 `./scripts/check-core.sh core-test-tsan`。 |
| T34 | 148 组 Device 样本包含每例 RSS、同一路径的计时和工作区峰值、同语义串行误差、近似梯度相对 Exact 的误差，以及同级 Device API 的 default.qubit 和 lightning.qubit 对照。129/257/512 wires 为宽字长前向样本。16-wire C++ 单 limb 与通用八 limb 对照 Julia v0.9.2，所有原始采样分离首次调用、预热和稳态。 |

8-wire Local Jacobian 与 Rewind VJP 相对无截断 Exact 的 L2 误差分别约为 0.2156、0.1616，方向余弦约为 0.9765、0.9870。结果为单机固定 workload，适用的对照边界和重跑方法见 [benchmark README](benchmarks/README.md)。本地产物位于 `build/m5/review`，可交付的证据 ZIP 含 runtime JSON/CSV、C++/Julia 原始采样、误差–时间–内存对照、工具版本和 M4 至本轮的准确源码差异。

验收环境为 macOS 27.2.1 / Apple M4 arm64、Homebrew LLVM 23.1.6、CPython 3.13.18、PennyLane 0.45.1。`./scripts/check.sh` 通过 54 项 CTest、371 项默认 pytest（9 项可选接口用例跳过）、Ruff、clang-format、clang-tidy、fixture 检查、VQE 和 Release benchmark 冒烟。隔离 Release wheel 通过全部 380 项 pytest，含 Torch 2.15.0 和 JAX/JAXlib 0.7.1。Apple Clang 21.0.0 下的 ASan/UBSan 通过 54 项。复审确认旧的 `core-test-tsan` 测试预设指向 ASan/UBSan 目录，因此这次记录只能作为 ASan/UBSan 的验收证据。远端验收以本轮提交的 CI 为准。

[CI 47629555789](https://github.com/espREssOOOHHH/pennylane-pauliprop/actions/runs/47629555789) 的 macOS Quality 与 Linux ASan/UBSan 通过。Ubuntu LLVM 18 将 Catch2 宏展开计入字长回归函数的复杂度。本轮将 Jacobian 与 JVP 的断言拆为两个函数，并保留断言和输入覆盖。

## M5 最终复审（2026-12-07）

复审基线为 `40cef35`，其 [CI 47629957198](https://github.com/espREssOOOHHH/pennylane-pauliprop/actions/runs/47629957198) 的 Linux/macOS Quality 与 Linux ASan/UBSan 均通过。以下验收对应此基线加本节整改的工作区。

- T32。增加基于 canonical 首尾项的跨候选块相消用例。Hash 和 Sorted 在 1/2/4/8 线程下各重复三次，对照最终项、期望值及完整传播统计。
- T33。修正 CTest 的 TSan 构建目录。新增 VJP 窗口的受控故障测试，在首行仍占用预算时触发末行超限，检查错误顺序及同一分配器能否重新使用完整预算。Device 回归以同样的四个单项测量覆盖深电路进入梯度计算后的超限和同一 Device 的重试。SDS、ADR 与双语 README 明确只读 gate IR 和 Clifford wire 向量按输入存储计量。
- T34。复审独立核对了前一轮 148 组 Device 配置、740 个计时样本、C++/Julia 采样与 Pareto 数据。整改复用了相同的 benchmark 口径和数据。

macOS 27.2.1 arm64，Homebrew LLVM 23.1.6，CPython 3.13.18，PennyLane 0.45.1。`./scripts/check.sh` 通过 57 项 CTest、372 项默认 pytest（9 项可选接口用例跳过）、静态检查、VQE 和 Release benchmark 冒烟。隔离 Release wheel 专项验证通过 381 项 pytest，含 Torch 2.15.0 及 JAX/JAXlib 0.7.1。TSan 和 ASan/UBSan 通过 `CXX=/usr/bin/clang++ ./scripts/check-core.sh core-test-sanitized core-test-tsan` 复现，使用 Apple Clang 21.0.0。核验 CTest 分别从 `build/core-test-sanitized` 和 `build/core-test-tsan` 执行，后者的测试二进制链接 TSan 运行库。两套 sanitizer 各通过 57 项核心测试。


## M6 发布候选首轮（2026-12-07）

以 `develop` 的 `2b96067` 为基线。候选使用 v0.0.2。CI 先生成 sdist，再使用 cibuildwheel 3.3.1 构建、修复和安装各平台 wheel，把通过检查的候选归档到 Actions。

| 验收 | 当前覆盖 |
|---|---|
| T35 | 目标矩阵为 Linux x86_64（manylinux_2_28）与 macOS arm64（部署目标 15.0），每个平台覆盖标准 CPython 3.12–3.14。`python -I scripts/check-wheel.py` 从独立环境验证 wheel 和原生扩展的版本、PennyLane 插件发现、多测量前向及原生一阶梯度。运行检查仅暴露虚拟环境 PATH，并阻断 Python 网络连接和外部进程调用。 |
| T36 | sdist 包含项目 LICENSE、NOTICE、nanobind 3.1.0 与 robin-map 的许可文本以及验收脚本。wheel 核对 SPDX 许可表达式及实际随附文本。双语 README 公开候选平台、能力与使用边界。 |

本地 macOS 27.2.1 / Apple M4 arm64 / Homebrew Clang 23.1.6 从同一 sdist 构建三个 `macosx_15_0_arm64` wheel。Python 3.12.13、3.13.18、3.14.6 分别在独立 venv 使用锁定运行时依赖完成检查，PennyLane 为 0.45.1。cibuildwheel 枚举了全部六个目标，远端构建和验收以实际运行结果为准。Windows 等其他平台还需单独执行原生可行性验证。

完整质量门禁 `./scripts/check.sh` 通过 57 项 CTest、372 项默认 pytest
（9 项可选接口用例跳过）、静态检查、fixture、VQE 和 Release benchmark 冒烟。

## M6 发布候选收尾（2026-12-07）

首轮提交 `996698d` 的 [wheel 矩阵](https://github.com/espREssOOOHHH/pennylane-pauliprop/actions/runs/47749435121) 与[质量 CI](https://github.com/espREssOOOHHH/pennylane-pauliprop/actions/runs/47749435036) 均通过。本轮候选继续使用 v0.0.2。

- T35。CI 构建一次 sdist，再由两组目标平台构建、安装并检查六个正式候选 wheel。Windows x64、Linux aarch64 和 macOS Intel 使用 CPython 3.13 运行同一隔离安装检查，用于确认原生可行性。
- T36。候选汇总校验项目名、版本、六个受支持的 wheel 标签和许可清单，逐文件比较 sdist 与 wheel 的许可文本。汇总通过后生成 `BUILD-INFO.txt`、`SHA256SUMS` 及统一 Actions 产物 `pauliprop-release-candidate`。版本变更、安装范围及限制见 [v0.0.2 候选说明](docs/2026-12-07_v0.0.2-release-notes.md)。
- 验证基于 `996698d` 加本节关联改动。锁定 cibuildwheel 3.3.1 的三个可行性选择器均能解析。候选汇总单元测试覆盖成功、缺失、重复、意外平台及许可内容不一致。实际原生测试与归档结果见候选工作流。


## M6 审查整改（2026-12-08）

在 `8ca5594` 的基础上修复 M6-01 至 M6-05。该基线的[候选矩阵](https://github.com/espREssOOOHHH/pennylane-pauliprop/actions/runs/47750669281)和[质量 CI](https://github.com/espREssOOOHHH/pennylane-pauliprop/actions/runs/47750669338)均通过。

- T35。来自同一 sdist 的六个正式 wheel 按单个发行标签验收。Linux 使用 auditwheel 的 `--only-plat`，保留目标 manylinux 标签。三项 CPython 3.13 原生可行性验证沿用同一安装检查。
- T36。候选汇总器核对 wheel 文件名与内部 WHEEL、PEP 639 许可声明、Requires-Python 和 sdist 中的 Julia 上游许可。上游许可仅随包含参考工具和 fixture 的 sdist 分发。SHA-256 清单覆盖六个 wheel、sdist 与 BUILD-INFO；归档上传后，流水线重新下载、逐文件对比并复算校验和。
- 本地用 `pytest -q tests/test_release_candidate.py` 验证候选集和篡改回归。环境为 macOS arm64、Python 3.13.18、PennyLane 0.45.1。正式候选验收以此次代码提交的候选矩阵和质量 CI 为准。

同内容工作区通过完整门禁（57 项 CTest、389 项默认 pytest、9 项可选用例跳过）。
隔离 Release wheel 验证通过 398 项 pytest，含 Torch 与非 JIT JAX。

最终提交 `eb0f9cb` 的 [候选矩阵](https://github.com/espREssOOOHHH/pennylane-pauliprop/actions/runs/48004548887)
和 [常规 CI](https://github.com/espREssOOOHHH/pennylane-pauliprop/actions/runs/48004548813) 均通过，随后快进合入 `develop`。

## M7 固定概率单线噪声（2026-12-08）

本轮从 `eb0f9cb` 开始。通道仅接受固定概率，梯度作用于电路中的可训练旋转参数。
实现和数学契约见 [M7 噪声 ADR](docs/adr/2026-12-08_m7-single-wire-noise.md)。

| 验收 | 验证入口 |
|---|---|
| T37 | `tests/test_device_noise.py` 对照 default.mixed 的单线及多线 Pauli 期望、Hash/Sorted、线标签映射和概率边界；65-wire 完全阻尼用解析复位态对照 |
| T38 | `tests/test_device_noise.py` 用 default.mixed 的 backprop 核对原生及 transform 梯度，另检查 JVP/VJP、LocalTruncated 掩码及联合执行 |
| T39 | `cpp/tests/test_propagation.cpp` 和 `tests/test_device_noise.py` 覆盖概率与线索引校验、Z→I 归并相消、候选数、工作区预算、零概率门级截断及 Rewind/训练概率拒绝 |

本地验证对象为 `eb0f9cb` 加本节对应 feature 工作区。环境为 macOS
27.2.1 arm64、Homebrew LLVM 23.1.6、CPython 3.13.18 和 PennyLane 0.45.1。
`./scripts/check.sh` 通过 60 项 CTest、422 项 pytest（9 项可选接口跳过）、
Ruff、clang-format、clang-tidy、Julia fixture 检查、VQE 和 Release benchmark
冒烟。Apple Clang 21.0.0 的 `./scripts/check-core.sh core-test-sanitized` 通过
60 项 CTest，无 ASan/UBSan 报告。由同一工作区 sdist 构建的 macOS arm64
Release wheel 通过独立环境的插件冒烟及全部 431 项 pytest，含 Torch 2.15.0
与非 JIT JAX/JAXlib 0.7.1。

送审前在 `f72c3ff` 上补齐 T38 的非退化用例。对振幅阻尼前后的两个旋转角，
在三个非零 Pauli 候选被截断的条件下，用独立中央差分核对 Jacobian、JVP 和
VJP。Hash 与 Sorted 均通过。开发环境为 424 项 pytest 通过、9 项跳过，
复用生产代码相同的隔离 wheel 环境通过全部 433 项 pytest。
原生代码提交 `f72c3ff` 的 [远端 CI](https://github.com/espREssOOOHHH/pennylane-pauliprop/actions/runs/48016311006)
已通过 Linux、macOS 质量检查及 Linux ASan/UBSan。

## M7 独立审查整改（2026-12-08）

对照 `eb0f9cb` 到送审版本 `deabe7c` 的 Git 差异。用真实 PennyLane
0.45.1 复现 M7-01，原始批次第二条 tape 的振幅阻尼与退极化概率分别返回
约 2 和 4/3 的导数。原生梯度沿用 lowering 校验，显式梯度 transform
在上游展开前校验每条原始 tape。固定概率批次保留原有梯度行为。

| 审查项 | 整改及测试位置 |
|---|---|
| M7-01、06 / T39 | `tests/test_device_noise.py` 覆盖真实 QNode 和 `qml.execute` 的 tape 顺序、线程与四种求导方法，校验真实 nanobind 的坏 wire、概率、槽位和空测量组合。直接 `Device.execute` 仅做前向。配置 Rewind 的含噪声求导明确失败，含 `best`。 |
| M7-02 / T37 | `cpp/tests/test_propagation.cpp` 持久化 32 项通道 Pauli 映射。Python 使用不同字宽上的相干态与跨 limb Bell 态验证完全阻尼，内点使用 `default.mixed`。 |
| M7-03、04 / T38 | 结构零传播、非幺正分支的精确相消、权重截断的非零梯度、五个步长的固定掩码差分。独立多测量 Exact Jacobian、JVP、VJP 对照 `default.mixed`，并验收 LocalTruncated 多测量及联合执行。 |
| M7-05 / T37、T39 | C++ 覆盖系数/权重阈值相等、通道候选跨块相消和 `max_terms`。Python 覆盖两种前向后端及原生梯度入口的工作区边界，与同一 Device 的并行失败后重试。 |
| M7-07 | SDS、ADR 和双语 README 同步通道范围、标量概率及原始 tape 的验证契约。 |

本地验收对象为 `deabe7c` 加本节整改工作区。macOS 27.2.1 arm64、
Homebrew LLVM 23.1.6、CPython 3.13.18、PennyLane 0.45.1 下，
`./scripts/check.sh` 通过 65 项 CTest、520 项 pytest（11 项可选接口跳过）、
静态检查、Julia fixture、VQE 和 Release benchmark 冒烟。
Apple Clang 21.0.0 下 `./scripts/check-core.sh core-test-sanitized core-test-tsan`
分别通过 65 项 CTest，无 ASan/UBSan 或 TSan 报告。从本轮 sdist 构建的
macOS arm64 Release wheel 通过插件冒烟和全部 531 项 pytest，覆盖 Torch 2.15.0
及非 JIT JAX/JAXlib 0.7.1。远端结果以合入 `develop` 的同一提交对应的 CI 为准。

## M7 WSL2 验收（2026-12-09）

在 Ubuntu 24.04.5 LTS x86_64 / WSL2 对 `5cfae84` 的 Git 源码快照验收。
Clang 18.1.3、CPython 3.12.3、PennyLane 0.45.1、Catch2 3.16.1。
由于远端缺少 `clang-scan-deps`，仅在验证构建中设置
`-DCMAKE_CXX_SCAN_FOR_MODULES=OFF`。在隔离环境从锁定依赖构建并安装 x86_64
Release wheel，插件冒烟通过。65 项 CTest 与 520 项 pytest 通过，
11 项可选接口测试跳过。

## M8 解析计算基概率（2026-12-09）

从 `develop` 的 `5cfae84` 开始，将 FR-14 的小规模概率测量作为首个切片。
设计与边界见 [M8 概率 ADR](docs/adr/2026-12-09_m8-computational-probabilities.md)。
`tests/test_device_probabilities.py` 覆盖 T40–T42，含 default.qubit、
default.mixed、512-wire 稀疏电路、混合结果、广播、Tracker 和资源限制。
本轮之后补齐概率梯度与方差，见下节。

同一 WSL2 工具链从该 feature 工作区另建独立目录与 CPython 3.12.3 环境，
重新构建并安装 x86_64 Release wheel。隔离插件冒烟与 532 项 pytest 通过，
11 项可选接口测试跳过。原有 C++ 传播实现沿用 M7。

本机 macOS arm64 / LLVM 23.1.6 / CPython 3.13.18 / PennyLane 0.45.1
的完整质量门禁通过 65 项 CTest、532 项 pytest（11 项可选接口跳过）、
静态检查、Julia fixture、VQE 与 Release benchmark 冒烟。

## M8 测量收尾

从首轮提交 `914dca6` 增加 T43–T44。概率 Jacobian、JVP 和 VJP 使用
相同的线性变换及其转置，遵循 PennyLane 的多测量和参数形状。
方差对至多 16 项实系数 Pauli 和计算两个矩，先移除恒等偏置，并在平方
时跳过反对易项的相消对。方差走无损前向，FP32、checkpointing 和
sharded storage 仍属 FR-14 其他扩展。

`tests/test_device_probabilities.py` 对照独立解析导数及
`default.qubit`，覆盖混合测量、联合执行、空参数和 cotangent 形状。
`tests/test_device_variance.py` 对照 `default.qubit/default.mixed`，
覆盖恒等偏置、项数与资源限制。

macOS arm64、LLVM 23.1.6、CPython 3.13.18 和 PennyLane 0.45.1 的
完整质量门禁通过 65 项 CTest、542 项 pytest（13 项可选接口跳过），
以及静态检查、Julia fixture、VQE 和 Release benchmark 冒烟。
从整改工作区重新构建的隔离 macOS wheel 通过插件冒烟和全部 555 项
pytest，含非 JIT JAX/JAXlib 0.7.1 与 Torch 2.15.0 的概率梯度。
Ubuntu 24.04.5 LTS / WSL2 x86_64 使用 Clang 18.1.3 和 CPython 3.12.3
重新构建隔离 wheel，插件冒烟及 542 项 pytest 通过，13 项可选接口跳过。

## M8 独立审查整改

在 `510063f` 的真实 QNode 中复现 (10^8 Z + X) 方差误算为 0。
整改改用 Pauli 协方差及去重后的单位系数矩，避免大确定性分量吞掉小方差。
资源与 Tracker 按实际传播的矩计量，原始 observable 项数仍检查。数值范围及
FP64 矩的精度边界见 [M8 ADR](docs/adr/2026-12-09_m8-computational-probabilities.md)。

T40–T42 增加 8 个活跃 wire 的密集对照、512-wire 跨字纠缠、概率候选及
PMR 限制和失败后重试。T43 增加共享参数复合门、广播、混合形状、
异构批次及真实 Autograd、Torch、非 JIT JAX 回归。T44 增加确定性高动态
范围、相位、下溢溢出、输入项数、方差拒绝及重复矩复用。

验证对象为 `510063f` 加本节整改工作区。macOS arm64 / LLVM 23.1.6 /
CPython 3.13.18 / PennyLane 0.45.1 的完整门禁通过 65 项 CTest、591 项
pytest、静态检查、Julia fixture、VQE 与 Release benchmark 冒烟。补齐四个
回归后重跑全部 Python，595 项通过、13 项可选用例跳过。同生产代码的
macOS arm64 隔离 wheel 通过全部 608 项 pytest，WSL2 x86_64 /
CPython 3.12.3 隔离 wheel 通过 595 项、跳过 13 项，两边插件冒烟均通过。
纯原生实现未改动；基线 [CI](https://github.com/espREssOOOHHH/pennylane-pauliprop/actions/runs/48238945335)
的 Linux、macOS 质量检查和 Linux ASan/UBSan 均通过。


## M9a 固定概率 Pauli 翻转（2026-12-11）

被测源码为 `feature/20261211-m9a-pauli-flips` 工作区，基于 `49d55be`。
[设计 ADR](docs/adr/2026-12-11_m9-single-wire-noise.md) 记录三轴系数及原有噪声契约。

| 验收 ID | 验证内容 |
|---|---|
| T45 | C++ 两存储后端验证 I/X/Y/Z、四个概率点和 63/64、127/128、255/256 边界。Python 以 `default.mixed` 独立验证多观测量 |
| T46 | 真实 QNode 与 dense Jacobian 对照，覆盖通道两侧旋转、Exact JVP/VJP 和联合执行，另验证 Local 实际截断、固定掩码步长扫描和零 primal 的非零导数 |
| T47 | Python 及 native 绑定验证概率、wire、训练槽位、异构 batch、Rewind 拒绝规则、零概率截断 |
| T48 | 反序 wire 的概率、方差、期望值混合测量及 PMR 超限后同设备重试 |
| T49 | 工作区运行既有全套回归、静态检查、ASan/UBSan，记录四种通道在单线程与四线程的性能冒烟 |

macOS 27.2.1 arm64 / LLVM 23.1.6 / CPython 3.13.18 / PennyLane 0.45.1。
TDD 先复现 `Unsupported operation: BitFlip`。实现后 `./scripts/check.sh`
通过，含 67 项 CTest、691 项 pytest 和 13 项可选框架用例跳过。
`./scripts/check-core.sh core-test-sanitized` 通过 67 项 CTest。
在独立 venv 中安装同源码 Release 配置 wheel，运行
`python -I scripts/check-wheel.py` 和完整 pytest，704 项全部通过，
含非 JIT JAX 0.7.1 和 Torch 2.15.0。

WSL2 Ubuntu 24.04 x86_64 / Clang 18.1.3 / CPython 3.12.3 / PennyLane 0.45.1。
使用临时安装的 Catch2 3.16.1 执行 `cmake --preset core-test`、
`cmake --build --preset core-test` 和 `ctest --preset core-test`，
67 项通过。源码 wheel 以 `pip wheel --no-build-isolation --no-deps
-Ccmake.define.CMAKE_CXX_SCAN_FOR_MODULES=OFF` 构建，隔离安装后
通过 `python -I scripts/check-wheel.py` 和 691 项 pytest，跳过 13 项
缺少 Torch 或 JAX 的可选测试。模块扫描选项用于兼容该主机的 CMake 3.28 工具链。

同机基准使用 8 wires、8 层 RY/CNOT/固定噪声、16 个观测量、Sorted
及 Exact 联合 VJP。预热 2 次，采样 7 次，串行与并行结果一致。
DepolarizingChannel、AmplitudeDamping、BitFlip、PhaseFlip 的单线程/四线程
耗时中位数分别为 0.434/0.370、0.844/0.546、0.444/0.359、0.437/0.357 毫秒。
WSL2 的同负载中位数依次为 0.895/0.995、1.875/1.426、0.918/1.046、
0.938/1.207 毫秒，串行与并行结果一致。原始用例脚本及两台机器的
JSON 样本位于本机
临时目录 `/tmp/pauliprop-m9a-bench.gXn34E`。


## M9b 相位阻尼与 M9 全量回归（2026-12-11）

M9b 将 PennyLane 0.45.1 的 `PhaseDamping` 加入固定概率白名单。
TDD 先复现 `Unsupported operation: PhaseDamping`。三轴缩放保持 I/Z，
将 X/Y 乘以 `sqrt(1 - gamma)`。内点对照 `default.mixed`，完全去相干
端点按解析投影检查。端点 X/Y 无候选，计算基概率及其旋转梯度保持原值。

| 验收 ID | 本轮补齐 |
|---|---|
| T45 | 两种 C++ 存储在 63/64、127/128、255/256 边界验证 PhaseDamping 的五个概率点、完整 Pauli 映射及候选计数 |
| T46 | PhaseDamping 的真实 QNode、双侧旋转 Exact/Local 梯度、Local 固定掩码步长扫描、零 primal 梯度支撑和联合执行 |
| T47 | PhaseDamping 概率及 wire 验证、训练槽位、原始批次检查、Rewind 拒绝和零概率截断 |
| T48 | 三种 M9 通道的反序 wire 混合期望及概率 Jacobian/JVP/VJP，覆盖跨 limb 的期望、概率、方差前向混合和 PMR 重试 |
| T49 | T01–T44 与 M9 全套回归，两平台的 Release 配置隔离 wheel 验证及五种通道的 1/4 线程性能样本 |

被测源码为本分支 M9 工作区。隔离 wheel 和 WSL2 结果均基于最终功能源码，
其后只补了 C++ 枚举的格式尾逗号。macOS 27.2.1 arm64、LLVM 23.1.6、
CPython 3.13.18 上的完整检查通过 67 项 CTest、745 项 pytest 和 13 项可选
框架用例跳过；ASan/UBSan 通过 67 项 CTest。隔离 wheel
通过冒烟和 758 项 pytest，包含 JAX 0.7.1 和 Torch 2.15.0。

WSL2 Ubuntu 24.04 x86_64、Clang 18.1.3、CPython 3.12.3 通过
67 项 CTest。使用与 M9a 相同的离线依赖和禁用模块扫描的构建参数
打包 wheel，隔离冒烟和 745 项 pytest 通过，13 项可选框架用例跳过。
两平台均使用 PennyLane 0.45.1。

沿用 M9a 的 8 wire Exact 联合 VJP 负载，使用同机 M9a wheel 作对照，
固定 BLAS 线程，预热两次并记录 21 次采样。两平台的 1/4 线程输出一致，
同时记录中位数、MAD 和 PMR 峰值。PhaseDamping 的 1/4 线程中位数在
macOS 为 0.423/0.358 毫秒，WSL2 为 1.029/1.010 毫秒。
用例脚本、两台机器的 M9a/M9 原始 JSON 与核验来源已归档至
[基准记录](docs/research/2026-12-11_m9-benchmark.md)。

### WSL2 全量验证补跑

首次远端 CI 的 LLVM 18 检查报出 T45 测试函数复杂度超限。把
单个通道与目标 wire 的断言提取到测试辅助函数后，测试矩阵保持完整。

在 WSL2 测试目录使用同版 LLVM 工具、CPython 3.12.3 和项目锁定依赖，
为两套隔离环境安装 JAX 0.7.1、JAXlib 0.7.1 和 PyTorch 2.15.0+cpu。
独立 Release 配置 wheel 的插件冒烟和 758 项 pytest 全部通过，
两项 Autograd ComplexWarning 与 macOS 结果一致。
ASan/UBSan 和 TSan 均通过各 67 项 CTest。
质量门禁执行 `./scripts/check.sh`。离线预装 `uv.lock` 中的开发依赖，
在临时工具目录为 `uv sync` 增加 `--inexact`，以在重建扩展时保留两个
可选框架，仓库脚本沿用原有配置。原生用例使用
`./scripts/check-core.sh core-test core-test-release` 和独立 sanitizer presets。

### M9 独立审查整改

审查基线为 `979c3adb0a9f9ea4885330358e73ae37a3e08e87ffff399c2d3224bec40b2da5`。
M9-01 的真实 PennyLane QNode 测试确认，五种固定通道在四种执行方式下
拒绝概率数组，标量概率与旋转广播可一起使用。现有实现符合该契约。

- M9-02 固化三种新增通道的门序、严格零、Local 权重限制和独立测量
  VJP，覆盖单独与联合导数入口以及阈值等号与相邻浮点值。
- M9-03 在 4096 项的单一 observable 上检查活跃候选、截断和
  Hash/Sorted 的 1/2/4/8 线程结果，另测单测量 PMR 失败后同设备重试。
- M9-04 增加真实 QNode 的变换、Torch/JAX、动态及多字宽 wire、反序
  概率混合导数和相位阻尼与振幅阻尼组合。
- M9-05 将基准版本与原始样本归档到 [M9 基准记录](docs/research/2026-12-11_m9-benchmark.md)。

macOS 的 `./scripts/check.sh` 通过 69 项 CTest 和 859 项 pytest，
跳过 19 项未安装 Torch/JAX 的可选测试。WSL2 的隔离 wheel 测试使用
已验证的同功能源码二进制，运行整改后的测试集，通过插件冒烟和
878 项 pytest，零跳过。
WSL2 的完整质量门禁也通过 878 项 pytest，零跳过，并通过 69 项
Debug CTest。Release、ASan/UBSan 和 TSan 各通过 69 项 CTest。

## v0.0.4 发布与安装验证（2026-12-11）

发布标签指向 `89e0843`。首次运行通过候选产物校验和 wheel 回归，
TestPyPI 上传因 Sigstore Rekor 写入返回 HTTP 502 失败。重跑通过发布链，
PyPI 于北京时间 22:22 完成上传。两索引各有 6 个 wheel 和 1 个 sdist，
其 SHA-256 均与 GitHub Release 的 `SHA256SUMS` 一致。

在源码目录外的全新虚拟环境中通过
`python -m pip install --no-cache-dir --only-binary=:all: --index-url https://pypi.org/simple/ pennylane-pauliprop==0.0.4`
安装发布包，并将安装报告中的 wheel SHA-256 与 PyPI 元数据核对。WSL2
指定 `--no-deps` 从 PyPI 安装本包，再从本地 wheel 缓存安装运行及测试依赖，以缩短公网下载时间。

| 环境 | PyPI wheel 标签 | `scripts/check-wheel.py` | `pytest -ra` | `pip check` |
| --- | --- | --- | --- | --- |
| macOS arm64，CPython 3.13.18 | `cp313-cp313-macosx_15_0_arm64` | 通过 | 878 通过，零跳过 | 通过 |
| WSL2 Ubuntu 24.04 x86_64，CPython 3.12.3 | `cp312-cp312-manylinux_2_28_x86_64` | 通过 | 878 通过，零跳过 | 通过 |

测试使用 v0.0.4 标签下的 `scripts/check-wheel.py` 及 `tests/`，
PennyLane 0.45.1、JAX 0.7.1 和 PyTorch 2.15.0（WSL2 为 CPU wheel）。
两边均验证 `pauliprop.cpu` 加载及解析期望值、原生一阶梯度、概率、方差、
固定概率噪声通道，并各出现两条 Autograd `ComplexWarning`。

## M10b Cached Reverse checkpoint/recompute（2026-12-12）

验证基线为 `feature/20261212-m10-checkpoint-recompute` 的 M10b 工作区，
从 `9d94437` 开始。默认保存完整 trace。设置 `checkpoint_interval`
后按非 no-op 门分段，保存 primal 和结构 support。反向逐段重放并统计
Tracker 的 `recomputed_steps`。JVP 走 Forward AD。

- T50、T51 在 `cpp/tests/test_gradient.cpp` 和
  `tests/test_checkpoint.py` 验证分段边界、跨 limb、结构零、含噪
  Local 截断、数值边界与独立测量。
- T52 验证存活词条和 PMR 预算、1/2/4/8 线程、异常清理和重试。
  本机与 WSL2 的 Debug、ASan/UBSan 和 TSan 各通过 73 项 CTest。
- T53 验证单独与联合 Jacobian/JVP/VJP、混合测量、异构 batch、
  共享参数及 Autograd、JAX 和 PyTorch。macOS CPython 3.13.18 和
  WSL2 CPython 3.12.3 的 Release 扩展各通过 893 项 pytest，零跳过。
  两边各有两条已知 Autograd `ComplexWarning`。
- T54 使用 PennyLane 0.45.1 的 Device 接口，macOS Clang 23.1.6 和
  WSL2 Clang 18.1.3 各测 24 组负载。预登记负载的间隔 16、32 均
  达到 PMR 至少降低 25% 及中位耗时至多 2.5 倍的门槛。
  命令、复测数据和小负载结果见 [M10 ADR](docs/adr/2026-12-12_m10-checkpoint-recompute.md)。

## M10 独立审计整改（2026-12-12）

审计基线为 Git tree `cb0c5ff513ee7a5ae3ca215c2613f623d657fb03e0eb115dde7f7b0b9baa3045`。
`TraceStep` 改为仅可移动，并增加从初始传播探测预算、仅在 replay
阶段失败及完整复用 PMR 的回归。T50–T53 补足原生宽度、Local 多段
固定 mask、跨 limb 混合概率、固定广播参数和框架噪声组合。
静态断言在修复前复现了可复制的所有权问题。

macOS arm64（CPython 3.13.18、Clang 23.1.6）和 WSL2 Ubuntu x86_64
（CPython 3.12.3、Clang 18.1.3）使用新建 Release wheel 与 JAX、
PyTorch 测试。两平台各通过 911 项 pytest，零跳过，并各通过
76 项 Debug、ASan/UBSan 和 TSan CTest。测试保留两条 Autograd
`ComplexWarning`。

T54 自动验收双平台各 588 条样本，并对照四测量下的 1／4 线程配置。
预登记的间隔 16 和 32 均通过两类负载的 PMR 和时间门槛。
运行命令、原始 CSV、median/MAD 和二进制指纹见
[M10 ADR 审计整改](docs/adr/2026-12-12_m10-checkpoint-recompute.md#独立审计整改)。

## M11 固定双线相关 XX 翻转（2026-12-12）

在 `feature/20261212-m11-correlated-xx-noise` 的 M11 工作区验证，
基线为 `develop@2a020e8`。立项用例为 Bell 奇偶校验及重复纠缠层后的
相关故障。实现 `CorrelatedXXFlip` 前，T55 的原生入口测试因无该门失败。
随后完成通道的稀疏映射、旋转梯度、截断和 checkpoint 重放。

- T55–T57 在 `tests/test_correlated_noise.py` 和
  `cpp/tests/test_propagation.cpp` 覆盖全 Pauli 映射、四种概率、
  反序与跨 limb、独立矩阵梯度和固定掩码、JVP/VJP、资源边界及重试。
- macOS arm64（CPython 3.13.18、Clang 23.1.6）和 WSL2 Ubuntu x86_64
  （CPython 3.12.3、Clang 18.1.3）各通过隔离 Release wheel 冒烟及
  972 项 pytest，零跳过。Debug、ASan/UBSan 和 TSan 各通过
  78 项 CTest。静态检查、Julia fixture 漂移检查及 VQE 冒烟通过。
- T58 每个平台完成 12 组基准、共 84 个样本。稠密参考最大绝对误差
  为 `7.22e-16`，原始数据和测量命令见 [M11 ADR](docs/adr/2026-12-12_m11-correlated-xx-noise.md#实测)。

## M11 独立审计整改（2026-12-12）

审计基线是工作树快照 `fd4cf17`。PennyLane 0.45.1 的前向
`qml.execute` 在合法 tape 后放置非法概率数组时，旧代码返回了数组
结果。构造时和每条原始 tape 的广播前校验都已覆盖该路径。
T55–T57 扩展了实际 Pauli 词及带符号映射、跨 limb 的 Local 奇偶校验
oracle、框架梯度、六种 derivative 入口以及重放预算和同设备重试。
T58 拒绝非有限输出及形状不符，在独立子进程中计量各配置的 RSS，
核对 12 组配置、每组七条样本以及线程数间的结果指纹。

修订后的 macOS 和 WSL2 Release wheel 各通过冒烟和 1,048 项 pytest，
零跳过，保留两条 Autograd `ComplexWarning`。全量 Debug、
ASan/UBSan 和 TSan 基线各为 81 项，最终 M11 C++ 回归在三种配置均复跑。
见 [M11 ADR 审计整改](docs/adr/2026-12-12_m11-correlated-xx-noise.md#独立审计整改)。

## 2026-12-13 M11.5 开发记录

M10/M11 已随 v0.0.5 发布。Actions 49066036027 发布任务成功，TestPyPI 与
PyPI 各有七个文件，SHA-256 一致。开发基线 develop@a85ab03，以下测试针对
feature/20261213-product-state 未提交工作区，不改变开发包版本。

- T59–T60 见 cpp/tests/test_gradient.cpp 与 tests/test_product_state.py。
  新增 product_prefix，覆盖门序、BasisState、多 limb、结构零及 checkpoint。
- T61–T63 见 tests/test_product_state.py。共享前向、加权 VJP 从缺少接口的失败
  测试起步，覆盖 B=1/2/8/16/32/64、跨 limb、噪声、同变量多槽位差分、
  线程一致性、失败重试与嵌套训练输入拒绝。
- macOS arm64，Homebrew LLVM 23.1.6、Python 3.13、PennyLane 0.45.1。
  uv sync --inexact --locked --group dev --reinstall-package pennylane-pauliprop
  后 pytest -q 1087 通过，2 条既有 ComplexWarning。Ruff、变更文件 clang-format、
  bindings 与 test_gradient 的 clang-tidy 通过。scripts/check-core.sh core-test
  core-test-sanitized 普通及 ASan/UBSan 各 82 通过。
- WSL2 x86_64，Clang 18、Python 3.12.3。缺 clang-scan-deps，关闭 CMake
  C++ module scanning 后离线 pip 构建 wheel 至单独 target，复用测试依赖。
  核实包导入路径后 python -m pytest -q 1087 通过，同样 2 条警告。
- benchmarks/m11_5/probe.py 的 10 线编码压力算例，峰值 1024 → 2 项，
  macOS PMR 387072 → 688 B，WSL2 364704 → 856 B。PMR 不含线路 IR 和输出。
  benchmarks/m11_5/training.py 的合成训练，前向和反向各 48 次传播，
  VJP 重放 1152 步，MSE 1.2079364456302366。对照逐样本 Exact，
  最大梯度绝对误差 macOS 1.48e-17 以内，WSL2 1.06e-17 以内，一步 SGD 一致。
- M11.5-0、T64–T65 未验收。用户报告单样本 667888 项、217.6 MiB、
  100 万梯度项曾触限并临时提高至 1200 万。未取得真实脚本和数据，尚无法
  逐门归因，默认预算不变。待补真实训练与配对计时、更多资源临界和 worker
  失败、GIL、TSan、远端质量门禁及正式发行环境验证。合成检查不代表性能达标。

## 2026-12-13 M11.5 审计整改

被测功能提交 bb7beaa041ad4e348eba56f69a2516c2ebf38a16b59ec4cb04e29fc33e5c9951。M115-01 至 03 采用显式动态范围限制和加权收缩，
04 修复变换重建 tape 时固定前缀被标为训练槽位，05、07、08 补测
tests/test_shared_review.py、tests/test_m5_runtime.py 及 scripts/check-wheel.py。
macOS 和 WSL2 pytest -q 各 1111 通过，两个既有警告。WSL2 Clang 18
开发 wheel SHA256 为 1af66fb0b0c6ea2070ce9de34687ecb7503c30c1b8598c1694cd99b900df1443。
本机 scripts/check-core.sh core-test core-test-sanitized core-test-tsan 各 82 通过。
TSan 仅覆盖核心，绑定并发另经 Python GIL 和 worker 测试。Ruff、变更 C++
的 clang-format 18 和本机 clang-tidy 通过。M115-06、09 的真实训练和
新平台性能证据尚缺，保留实验状态。历史 M11 采样不作本版本性能依据。

## 2026-12-14 M12 — 输入与联合 VJP

基线 develop@ffaeec597b133a7b9f367a2836d4de7daeefb3c349d9eab1049c8ee03fd41ca7，
feature/20261213-m12-input-vjp 未提交工作区。沿用开发版本 0.0.4。
v0.0.6 的 Actions 49126210406 正式 PyPI 与 GitHub Release 已成功。

- T66–T69 见 tests/test_shared_input_vjp.py、tests/test_m5_runtime.py、
  cpp/tests/test_gradient.cpp。特征导数以 X'=Z、Z'=-X 实现。仅输入梯度不建 trace，
  联合梯度在现有 Cached Reverse 的终端收缩一次。覆盖零因子、极值、跨 limb、
  有噪密度矩阵差分、PMR 边界、异常重试、线程一致性、GIL 与 checkpoint。
- T70 见 tests/test_shared_torch.py。可选 torch 模块支持 CPU FP64 一阶，
  包含冻结分支、重复槽位、同源链式梯度、版本检查、非连续输入和 AdamW。
- T71 未启用。普通 QNode 仍使用 broadcast_expand，未证明自动识别共享条件。
- T72 见 benchmarks/m12。真实 q4multi Butterfly-A 与 CH-SIMS v2，
  B=1/8/32，线程 1/4，K=None/16。两平台各 12 对均通过数值检查。
  最大绝对误差为 dx 3.47e-18、全部参数梯度 1.74e-17、更新值 5.02e-13，
  输出、loss 和物理槽位梯度差均为零。未达到普遍的 5× 输入、2× 反向、
  1.5× 整步候选目标。不据此关闭 T64/T65，也不改变 q4multi 默认训练路径。
- T73 本机 macOS arm64 LLVM 23.1.6、Python 3.13.18、Torch 2.15，
  source scripts/dev-env.sh 后 scripts/check.sh 通过，pytest 1148 通过，
  两条既有 ComplexWarning。scripts/check-core.sh core-test core-test-sanitized
  core-test-tsan 各 83 通过。TSan 仅覆盖核心。另对新增基准执行 Ruff，
  对变更 C++ 执行 clang-format 18。uv build 从 sdist 构建的隔离 wheel 在
  无 Torch 时通过 scripts/check-wheel.py，装 Torch 后 M12 专项 35 通过。
  WSL2 Clang 18、Python 3.12.3 本地 Release wheel 独立 target 加现有测试依赖，
  pytest 1148 通过、两条既有警告。尚未运行远端 CI 和正式发行矩阵。

### 2026-12-14 审查前复验

T69 新增并行联合收缩溢出后同 Device 重试及计数检查。T70 新增 retain_graph
两次反向、更新后重新绑定与解析梯度对照。仅追加测试，沿用上方构建。
macOS、WSL2 分别运行 pytest -q，均 1150 通过、2 条既有警告。

### M12 审查修订与集成范围（2026-12-14）

基线 ffaeec597b133a7b9f367a2836d4de7daeefb3c349d9eab1049c8ee03fd41ca7，
feature/20261213-m12-input-vjp 提交前工作区，开发元数据仍为 0.0.4。

- T66–69 修正跨 limb 严格零被提前报下溢。新增 128/256 位边界、负次正规数、
  等幅病态相消、512 线 B32 含噪多线程对照、terminal scratch 和 replay PMR
  失败重试。见 tests/test_shared_input_vjp.py 与 cpp/tests/test_gradient.cpp。
- T70 复现 NumPy 别名改变梯度后加入输入值快照。tests/test_shared_torch.py
  覆盖固定双线通道、非连续物理槽位、模板修改、空槽与冻结推理等 10 例。
  CI 新增 Linux 独立无 Torch wheel 冒烟及 CPU Torch 2.9.1 无跳过检查。
- T72 见 benchmarks/m12/README.md 与 tests/test_m12_report.py。历史矩阵仅供复核。
  本机复测 B32 full 单线程整步 1.043×。T64/T65/T72 保持开放，T71 延期。
- T73 macOS arm64 Clang 23.1.6 CPython 3.13.18 和 WSL2 x86_64 Clang 18.1.3
  CPython 3.12.3，PennyLane 0.45.1、Torch 2.15.0、JAX 0.7.1。重建后
  pytest -q 两端均 1173 passed，0 skipped，2 条已有 ComplexWarning。
  本机 ./scripts/check.sh 通过，基础环境 1140 passed、33 个可选依赖跳过，
  独立 wheel 无 Torch 运行 scripts/check-wheel.py 后安装 Torch/JAX 再跑全量。
  ./scripts/check-core.sh 普通、ASan/UBSan、TSan 各 85 通过。WSL2 独立 pip
  --target 构建，CMAKE_CXX_SCAN_FOR_MODULES=OFF，core-test、core-test-sanitized
  逐项 configure/build/ctest 各 85 通过。sanitizer 范围仅 C++ 核心。
  Feature 8f28d12a02ea3b7fd05ccd354bac0ed1ecf97d0df9a0ced6a5b3e0401b42a43f
  [GitHub Actions 49228739586](https://github.com/espREssOOOHHH/pennylane-pauliprop/actions/runs/49228739586)
  已通过 Linux/macOS quality、Linux ASan/UBSan 与 CPU Torch wheel 集成检查。

## 2026-12-14 M13-0 开发准备

M12 已合入 develop@b1a29f7，功能提交 8f28d12，T73 feature CI 已通过。
ADR §1.2 描述的是审查前快照。T64/T65/T72 仍开放，T71 延期。
本轮仅登记 [SDS §13.8](docs/SDS.md) 与 ADR。没有新增 Device 参数或跨调用缓存。

| 证据 | 当前可用内容 | 限制 |
|---|---|---|
| 真实 16Q | [M12 配对与单组复测](benchmarks/m12/README.md) | 整步未达到原目标，不能外推 32Q |
| 用户报告 32Q | B32/B96 的 Shift 分别 881/2327 ms，权重 VJP 421/436 ms | 分项未独立复跑，不能相加当作整步。135²=18225 不证明可因子化 |
| 合成入口 | 相邻 q4multi 仓库本地 scripts/demo32.py，SHA-256 dc6b0c339e298d5c96d0be70c5b7b7f5627cc687b435f8ffa581303e78f90800 | 未跟踪脚本，仅静态核对。随机特征与标签，不计入 T74。现有 quantum.py 固定 16 线 |
| 真实 32Q | 尚未确认冻结的训练配置与样本 | 未取得 A–D 配对结果，未作复用立项决定 |

### 下一轮输入与执行顺序

1. 确认真实 32Q 门序、线序、层数、测量、固定噪声、物理槽映射、参数和模型检查点。
   冻结样本 ID、预处理、编码角、上游梯度、随机种子、loss reduction、优化器状态。
   记录数据和脚本指纹，私有数据不入库。
2. 固定 v0.0.6 与已合入 M12 的 Release 构建，逐平台记录 wheel 哈希、实际加载路径、
   源码 SHA、编译选项、线程及资源上限。先用错误身份、非有限值、缺样本与失败记录
   编写验证器回归，再测小规模 oracle 和真实配对。
3. 按 SDS §12 冻结代表配置、checkpoint 与性能门槛。候选为总量子层降时 ≥15%、
   另一批次退化 ≤5%、峰值 PMR ≤1.5 倍且满足硬预算。尚未批准替代门槛。
4. macOS 与 WSL2 分别执行 A–D，分开记录无插桩计时和嵌套剖析。
   交付 T74 证据及是否继续的决策。没有真实依据时不进入生产实现。

### 2026-12-14 M13-0 前置修复：共享梯度下溢

基线 24ca483，feature/20261214-m13-32q-profiling 工作区。已发布 v0.0.7
可复现 32Q 全 π/2 异常，修复仅在开发构建（元数据 0.0.4）。
[数值决策](docs/adr/2026-12-14_shared-vjp-underflow.md) 修订 T59/T62/T66/T68。
tests/test_shared_input_vjp.py 新增 Decimal 乘积参考及极小 dual 经大系数恢复，
修复前 8 失败、2 通过。tests/test_shared_review.py 核验 1e-100 的有效梯度，
cpp/tests/test_gradient.cpp 核验指数对齐后的相消与溢出。

- macOS arm64 CPython 3.13、LLVM 23 与 WSL2 x86_64 CPython 3.12、Clang 18
  分别重建扩展，pytest -q 均 1183 通过、0 跳过、2 条既有 ComplexWarning。
  WSL2 使用独立 pip --target，CMAKE_CXX_SCAN_FOR_MODULES=OFF。
- 两端 Torch FP64 执行 q4multi scripts.demo32.bench(32,4,check=True,stress=True)，
  全 π/2 行所在批次最大输入误差 8.88e-16，联合与单独 dw 最大差 0。
  输入参考为同设备 Shift，权重对照共享同一反向实现。合成回归不替代 T74
  真实训练验收。未重跑 MOSI/MOSEI，未变更 q4multi 或发布包。
- 本机 scripts/check.sh 通过，基础环境 1150 通过、33 个可选依赖跳过，
  完整环境结果见上。追加两条核心测试后单独复查 clang-tidy 与核心测试。
  scripts/check-core.sh 普通、ASan/UBSan 和 TSan 三种配置各通过 87 个测试。

## 2026-12-22 SQF32 P1a 第一阶段（Track A）资源错误契约

按 [P1a 修复计划](docs/adr/2026-12-22_sqf32-p1a-failure-plan.md) 先交付库侧资源错误契约，[资源错误 ADR](docs/adr/2026-12-22_resource-error-contract.md) 记录决策、字段和备选。本阶段未修改 `q4multi`、签批包或任何证据，也未开始 Track B/C/E/F。被测对象为 `feature/20261214-m13-32q-profiling` 工作区；原有 M13/T74 未提交改动保留且不属本阶段。

| 验收 ID | 实现与测试 |
|---|---|
| T78 | `cpp/bindings.cpp` 用 nanobind 注册 `ResourceLimitError`，基类 `RuntimeError`，Python 包导出同名类型。`cpp/include/pauliprop/storage/workspace.hpp`、`propagation/propagator.hpp`、`differentiation/gradient.hpp` 为 `max_terms`、`max_input_contributions`、`max_gradient_terms`、`max_workspace_bytes` 追加位置、阶段和资源字段；bindings 追加 `measurement_index`、`tape_index`、`peak_workspace_bytes`。`propagator.hpp` 的必填上下文参数移除默认值；`_run_tape_jobs` 直接向原生入口传递实际 tape 序号，删除 Python 文本替换。默认无上限/统计路径恢复无计数快路径，峰值报告 `unavailable`；上限、统计或 `track_workspace=True` 路径报告实测工作区峰值。 |
| T12 / T31 | 既有资源用例外层仍捕获 `RuntimeError`；新增类型回归覆盖 Hash/Sorted、线程 1/2/4/8、同 Device 重试、tracker 失败无记录、原生批量 tape 索引及 shared 入口。阶段覆盖补充 `checkpoint_replay`、`rewind_forward`、`jvp`、`rewind_undo`、`unspecified`；另测逐测量作用域外的 `measurement_index=unavailable`、梯度/shared 输入贡献上限、shared/checkpoint 梯度预算、重复键拒绝与 `peak_workspace_bytes` 排除口径。`docs/SDS.md` §9 保留抽象类别 `ResourceLimitExceeded` 并映射到具体类型。 |

环境：macOS 27.2.1 arm64，CPython 3.13.18，PennyLane 0.45.1，Torch 2.15.0，JAX/JAXlib 0.7.1。常规质量构建使用 Homebrew Clang 23.1.7；独立核心与 sanitizer 使用 Apple Clang 21.0.0。未运行 WSL2、远端 CI 或正式发布矩阵。

| 检查 | 本轮结果 |
|---|---|
| `source scripts/dev-env.sh && ./scripts/check.sh`（`UV_CACHE_DIR=/tmp/pauliprop-uv-cache`） | 通过：91/91 CTest，1185 pytest 通过、33 个可选依赖跳过（同步后的开发环境无 Torch/JAX）、2 条既有 ComplexWarning，Ruff、clang-format、clang-tidy、fixture 检查、VQE 和 Release benchmark 冒烟通过 |
| 恢复可选依赖后的 `.venv/bin/python -m pytest -q` | 1218 通过、0 跳过、2 条既有 ComplexWarning |
| `ctest --preset core-test --output-on-failure` | 91/91 通过 |
| `CXX=/usr/bin/clang++ ./scripts/check-core.sh core-test-sanitized` | 91/91 通过，无 ASan/UBSan 报告 |
| `CXX=/usr/bin/clang++ ./scripts/check-core.sh core-test-tsan` | 91/91 通过，无 TSan 报告 |
| 临时源码 wheel 与隔离 venv | 本地主机 wheel 构建成功；`python -I scripts/check-wheel.py` 通过；额外验证批量失败经原生收到 `tape_index=1`、`max_terms` 字段与未跟踪峰值哨兵。产物仅在临时目录，未发布。 |

CR 复核整改：A1 改为原生传参；A2 用 Release wheel 做 ABBA 实测，始终计数使多线程前向/梯度/VJP 达基线的 2.32–2.45 倍，改回按需计数后各例中位数在基线 ±1.5% 内，并把工作区峰值的排除项写入 ADR/SDS；A3 移除默认上下文。B1–B6 分别以显式 `unavailable` 哨兵、去重追加助手、恢复 `track_workspace` 语义、补齐阶段与入口测试、稳定跨线程断言、保留抽象异常类别并增加映射说明处理。A/B 原始记录为开发机 `/tmp/pp-perf-always-on.jsonl`、`/tmp/pp-perf-gated.jsonl`；基准不在提交内。
