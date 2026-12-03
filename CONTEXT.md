# 当前进度

更新：2026-12-03（Asia/Shanghai）。唯一设计契约：[SDS](docs/SDS.md)；开发规则：[AGENTS](AGENTS.md)。M3 审查整改已合并至 `develop`（合并提交 `2bc3d9c`）；当前继续在 `feature/20261202-dev-guidelines` 开发 M3。`main` 不接收日常功能提交。

## 阶段与待验收

| 阶段 | 当前状态 | 出口与剩余工作 |
|---|---|---|
| M0–M1 | 已完成 | T01–T06；代数、存储、Julia 参考环境、工具链 |
| M2 | 已验收并合入 develop | T07–T15 的 C++ 部分；完整 JSON 驱动逐门及全电路 oracle、多种子差分、基础 benchmark；Linux/macOS quality 与 Linux ASan/UBSan 远端 CI 通过 |
| M3 | 开发中：首个 analytic Device 执行切片已接 C++ 核心 | T09 的基础 `default.qubit` 对照、T15 的显式拒绝、多测量/BasisState、精确梯度 transform 与有损 finite-diff 策略已有 Python 测试；Rot/PhaseShift/T/SX 的受限分解与深度/门数限制已加入；完整 preprocess、更多门/observable、广播参数已由 preprocess 展开并恢复结果形状；固定系数 VQE smoke、训练系数/配置/wire/非有限输入拒绝测试已加入；完整 T16–T20 仍待完成 |
| M4 | 未开始 | T21–T31 原生一阶微分；目前没有 native Jacobian/JVP/VJP |
| M5 | 未开始 | T32–T34；Sorted 事务式 bulk builder、复用缓冲、窄字宽派发、完整 workspace 预算、仅 expectation 的结果路径 |
| M6 | 未开始 | T35–T36 发布、wheel/许可/平台矩阵 |

`max_terms` 限制 canonical 初始项及每门非零预归并候选；`max_input_contributions` 限制原始 observable 项（含重复）。`max_workspace_bytes` 在 M2/M3 显式拒绝，不是已实现的内存预算。近似截断依序列化门日程执行；Identity/GlobalPhase 跳过，零角度和全 I rotation 仍触发归并与截断。详情见 [资源与日程 ADR](docs/adr/2026-12-02_m2-resource-schedule.md)。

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

main/develop 的 PR、必需 CI 和审查保护仍待管理员配置；不可描述为已启用。M2 合并已完成；M3 新增开发继续留在 feature，使用 SSH 推送。上游 Julia 环境固定 PauliPropagation.jl v0.9.2；fixture 来源与重现命令见 [reference/julia/README](reference/julia/README.md)。旧的逐次验证、机器临时路径和诊断见 [M2 历史记录](docs/research/2026-12-02_m2-history.md)。

## M3 审查整改（2026-12-02）

本轮被测源码提交为 `6ab8f1e`；完整本地检查在提交前同内容工作区执行，提交后源码未变。审查意见 46–54 的处置见 [M3 边界 ADR](docs/adr/2026-12-02_m3-review-boundaries.md)。

| 验收 ID | 当前实现/测试 | 剩余限制 |
|---|---|---|
| T09 | 2/4/8/12 wire 结构化 QNode 与 default.qubit 对照；C++ Julia/密集 oracle 保持通过 | 更广随机 Python 电路矩阵可继续扩充 |
| T15 | 多测量、异构 tape batch、固定系数 Hamiltonian 独立传播；采样等显式拒绝 | 完整生产 batch 性能未优化 |
| T16 | 插件发现、设备构造与 native 扩展调用测试通过 | 干净 wheel/发布矩阵属 M6 |
| T17 | RX/RY/RZ、Clifford、BasisState、Rot/PhaseShift/T/SX/CRX/CRY/CRZ/Toffoli/CSWAP 受限分解、动态/固定 wires、广播前向 | 更广分解待完成 |
| T18 | Rot 非线性共享参数的 best/shift/finite-diff 梯度、T/SX adjoint、CRX/CRY/CRZ parameter-shift 对照、损失有限差分日程测试 | 广播参数 Jacobian 由 PennyLane 0.45.1 transform 抛 NotImplementedError；原生梯度属 M4 |
| T19 | 训练 observable 系数、未知 wires、噪声/MCM、state/sample/counts/variance/density、有限 shots、低层配置负例 | 更多边界矩阵可扩充 |
| T20 | 固定系数两 wire VQE smoke，能量及梯度对照 default.qubit；`max_weight` 有损梯度策略回归测试 | 发布级示例与性能基线待完成 |

| 检查 | 本轮状态 |
|---|---|
| `source scripts/dev-env.sh && ./scripts/check.sh` | 通过：本轮 `max_weight` 梯度策略修复后 42/42 CTest、63/63 pytest、Ruff、clang-format、clang-tidy、native 重建及 Release benchmark smoke |
| 远端 CI | 已推送；CI 结果待核实 |
