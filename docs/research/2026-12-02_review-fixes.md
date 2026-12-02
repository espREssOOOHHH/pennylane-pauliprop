# Consolidated Review 整改记录

- 日期：2026-12-02（Asia/Shanghai）
- 类型：审查整改 / 设计决策记录
- 状态：本地与双平台远端 CI 已通过；分支保护为管理员待办
- 版本：0.1
- 来源：用户提供的 Consolidated Code Review（30 条评论）
- 相关文档：[SDS](../SDS.md)、[ADR](../adr/2026-12-02_core-contract.md)、[CONTEXT](../../CONTEXT.md)

## 摘要与范围

在用户授权的现有 feature 分支继续整改，建立 develop 并将原分支迁移到 `feature/20261202-dev-guidelines`。完成 M1 存储契约修正、独立 oracle、工具链与文档整改；传播和微分仍按 SDS 的后续里程碑执行。本文仅整理与仓库整改相关的技术内容。

## 调研方法与证据

| 证据 | 类型 | 结果与限制 |
|---|---|---|
| 新增存储回归测试并重新构建 | 事实 | 修复前 4 类失败，修复后通过 |
| 逐 wire 乘法表与显式矩阵 | 事实 | 独立验证相位、对易与 weight，覆盖所有 limb 边界 |
| native Python smoke | 事实 | 缺少绑定时失败；重建后执行真实 C++ PauliWord 逻辑 |
| 普通/Release/sanitizer 完整 configure/build/test | 事实 | 本地全部通过；精确环境与修订见 CONTEXT |
| Julia 固定版本 exporter | 事实 | 环境、锁文件、来源与覆盖范围见 reference/julia/README.md |
| 双平台 GitHub CI | 事实 | run 46809222601：Linux/macOS quality 与独立 Linux sanitizer 全部通过，精确修订见 CONTEXT |

## 评论逐项对应

| 评论 | 落地位置与决定 |
|---|---|
| 01 | AGENTS 保留持久规则；阶段和下一步只在 CONTEXT |
| 02 | 实现/commit/push/merge 分别授权；review-only 保持只读 |
| 03 | main/develop/feature/release/hotfix，来源/PR目标/回合规则；迁移已执行；保护配置待管理员核实 |
| 04 | 唯一活跃 docs/SDS.md，原日期 SDS 移动，设计决定进入 docs/adr |
| 05 | AGENTS/README 明确 configure→build→test；check-core.sh 统一执行 |
| 06 | RAII、所有权、自包含头文件、const、异常保证和边界/热路径校验规则 |
| 07 | CONTEXT 记录修订、OS/架构、编译器、依赖、命令和实际结果 |
| 08 | T01–T06 逐项状态；后续 T 编号保留未实现或部分完成状态 |
| 09 | 两种 sum 都在 erase_if 前归并并移除精确零，0.006+0.006 阈值测试 |
| 10 | size 为逻辑唯一非零数，storage_size 为物理记录数 |
| 11 | 首次成功 add 绑定维度；空化保留；clear 重置 |
| 12 | 拒绝 NaN/Inf/累加溢出，add 失败原值及维度不变 |
| 13 | for_each_term 借用遍历，snapshot_terms 明确拥有副本；说明回调引用生命周期 |
| 14 | Sorted 规范化与快照共用稳定排序/原地归约逻辑，复用 vector 容量 |
| 15 | 直接包含 functional；简化 set 校验与位写入；WireMap 暂无新增拆分需求 |
| 16 | 独立 Linux ASan/UBSan CI job |
| 17 | Ubuntu x86_64、macOS arm64 质量矩阵；本地与远端状态分别记录 |
| 18 | uv 0.11.24、LLVM18 CI 基线、锁定 sync、精确隔离构建依赖与版本记录 |
| 19 | check.sh 强制 rebuild/reinstall editable 扩展；pytest 执行 native 功能 |
| 20 | 所有 CTest presets noTestsAction=error |
| 21 | Debug 开发、Release wheel 与优化核心 preset 分开 |
| 22 | warning 与 sanitizer 编译/链接参数 PRIVATE 作用于第一方目标 |
| 23 | 开发专用 reference/julia：Project、真实 Manifest、exporter、fixtures、许可/来源记录 |
| 24 | 同一共享输入送入两个后端，覆盖4种 limb 宽度、碰撞、原顺序与 shuffle |
| 25 | 独立乘法表/对易奇偶/weight oracle，结合律保留为额外性质 |
| 26 | 多 limb 乘积和相位、hash/equality/order/serialization，覆盖最大宽度 |
| 27 | 重复词密集输入、消去、十进制固定顺序归约与补偿 long double 参考 |
| 28 | qml.device 公开发现路径、wire 保留、execute 显式未实现 |
| 29 | Catch2 T编号 tags、固定 seed、失败输入上下文 |
| 30 | SDS §14 明确 M0/M1 基线、M2 传播、M3 QNode、M4 微分；早期实验限时独立记录 |

## 验收与限制

本地验证结果、上游 fixtures 的实际导出记录、远端 CI 和分支保护待办以 CONTEXT 为准。Sorted dirty add 为一致的溢出检查接受线性成本；dirty size 可分配快照。未提供性能达标结论，未宣称生产传播/QNode/微分已实现。

## 变更记录

| 日期 | 版本 | 修改 |
|---|---|---|
| 2026-12-02 | 0.1 | 对应全部30条评论，记录实现位置及剩余外部验证 |
