# 当前进度

更新：2026-12-02（Asia/Shanghai）。唯一设计契约：[SDS](docs/SDS.md)；开发规则：[AGENTS](AGENTS.md)。当前在 `feature/20261202-dev-guidelines` 完成 M2 第三轮审计整改，尚未合并到 `develop`。`main` 不接收日常功能提交。

## 阶段与待验收

| 阶段 | 当前状态 | 出口与剩余工作 |
|---|---|---|
| M0–M1 | 已完成 | T01–T06；代数、存储、Julia 参考环境、工具链 |
| M2 | 原生核心已实现；第三轮整改本地验证通过；远端验收42/42，通过；无 sanitizer 报告 | T07–T15 的 C++ 部分；完整 JSON 驱动逐门及全电路 oracle、多种子差分、基础 benchmark；本轮 CI 待验证 |
| M3 | 未开始 | Device/serializer/preprocess、T16–T20、T09 的 `default.qubit` 端到端对照、T15 的 Python 不支持操作/测量拒绝、QNode/VQE、梯度 transform 策略 |
| M4 | 未开始 | T21–T31 原生一阶微分；目前没有 native Jacobian/JVP/VJP |
| M5 | 未开始 | T32–T34；Sorted 事务式 bulk builder、复用缓冲、窄字宽派发、完整 workspace 预算、仅 expectation 的结果路径 |
| M6 | 未开始 | T35–T36 发布、wheel/许可/平台矩阵 |

`max_terms` 限制 canonical 初始项及每门非零预归并候选；`max_input_contributions` 限制原始 observable 项（含重复）。`max_workspace_bytes` 在 M2/M3 显式拒绝，不是已实现的内存预算。近似截断依序列化门日程执行；Identity/GlobalPhase 跳过，零角度和全 I rotation 仍触发归并与截断。详情见 [资源与日程 ADR](docs/adr/2026-12-02_m2-resource-schedule.md)。

## 最新验证

当前代码修订基线 `855f26b6df4ad268d49cb50c33a05dfa5ae5412d26b58c8817b0d4a64aa3e236`，第三轮整改在当前工作区完成；源码提交后记录唯一被测 commit。环境：macOS 27.2.1 arm64；Homebrew LLVM 23.1.6（完整检查）、Apple Clang 21.0.0（独立 core/sanitizer）、CMake 4.5.1、Ninja 1.13.2、Catch2 3.16.1、Python 3.13.18、uv 0.11.24、PennyLane 0.45.1。

| 检查 | 本轮结果 |
|---|---|
| `cmake --preset core-test && cmake --build --preset core-test && ctest --preset core-test` | 42/42，通过（工作区） |
| `source scripts/dev-env.sh && ./scripts/check.sh` | 通过：42/42 CTest、11/11 pytest、Ruff、clang-format、clang-tidy、Release benchmark build/smoke |
| `./scripts/check-core.sh core-test-sanitized` | 42/42，通过；无 sanitizer 报告 |
| Release benchmark build/smoke + fixture generator lint/drift | 通过；脚本与 benchmark 纳入格式和静态检查，生成数据与 JSON 一致 |
| 远端 Linux/macOS quality + Linux sanitizer CI | 本轮未运行；上轮 [46819942199](https://github.com/espREssOOOHHH/pennylane-pauliprop/actions/runs/46819942199) 三项通过，仅代表 `855f26b` |

## 仓库管理与参考

main/develop 的 PR、必需 CI 和审查保护仍待管理员配置；不可描述为已启用。分支合并须先完成本轮验证，使用 SSH 推送。上游 Julia 环境固定 PauliPropagation.jl v0.9.2；fixture 来源与重现命令见 [reference/julia/README](reference/julia/README.md)。旧的逐次验证、机器临时路径和诊断见 [M2 历史记录](docs/research/2026-12-02_m2-history.md)。
