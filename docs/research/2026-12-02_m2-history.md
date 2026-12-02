# 当前开发进度

更新：2026-12-02（Asia/Shanghai）。设计契约：[SDS](docs/SDS.md)；路线图：[四阶段规划](docs/research/2026-12-01_research-plan.md)。

## 分支与范围

当前为阶段一「基础内核与工程基线」（M0–M2）。工作分支 `feature/20261202-dev-guidelines` 是用户批准的原 `feat-20261202-dev-guidelines` 重命名，沿用已有历史；本次继续开发前，用户已将 feature 合入 develop，本地 feature 快进到 `origin/develop` 合并提交 `d00b1e8`，随后在 feature 上继续 M2。feature 的 PR 目标为 develop；本次变更不合并到其他分支。

永久分支 main/develop；独立新工作从 develop 创建 feature，release/hotfix 的来源、目标和回合规则见 AGENTS。公开 GitHub branches API 已核实 main/develop 的 `protected=false`，本任务未启用保护。Git 推送使用 SSH；用户随后提供了 Edge 的 GitHub 登录会话用于读取 CI 日志。保护仍作为仓库管理员待办：在 Settings 配置 PR、必需 CI 检查和审查保护。不得将文档要求描述为已启用的保护。

## 里程碑与逐项验收

M0/M1 工程与核心已实现；本地 T01–T06、sanitizer、固定 Julia baseline 及 Linux/macOS 远端 CI 已验证。M2 原生传播核心已实现；审计整改后的完整质量门禁与远端 CI 状态见下方最新验证表。PennyLane `execute`/QNode 适配和不支持操作的 Python 侧拒绝测试仍属 M3；M2/M3/M4 的范围按 SDS §14 区分，早期可行性实验不代替验收。

| ID | 实现状态 | 本地验证状态 | 关联测试 |
|---|---|---|---|
| T01 | 已实现 | 通过：16 对显式矩阵乘积/相位、非法更新原子性 | test_pauli_algebra.cpp `[T01]` |
| T02 | 已实现 | 通过：独立逐 wire 乘法表、对易奇偶、weight；固定 seed 相位结合律 | test_pauli_algebra.cpp `[T02]` |
| T03 | 已实现 | 通过：全部规定宽度、limb 交界乘积/相位/hash/order、未使用位拒绝 | test_pauli_algebra.cpp `[T03]` |
| T04 | 已实现 | 通过：序列化、任意标签映射、端序和非法输入 | test_pauli_algebra.cpp `[T04]` |
| T05 | 已实现 | 通过：归并/查找/相消/排序、维度、逻辑 size、merge-before-filter、NaN/Inf/overflow、遍历快照 | test_pauli_sum.cpp `[T05]` |
| T06 | 已实现 | 通过：共享碰撞输入跨后端/宽度、插入重排、补偿 long double 参考 | test_pauli_sum.cpp `[T06]` |
| T07 | 已实现 | 通过：单/双 wire 全 Pauli 密集矩阵对照、逆门恢复、非法输入、spectator wires、limb 边界 | test_clifford.cpp `[T07]` |
| T08 | 已实现 | 通过：全部两 wire Pauli 生成元/被传播词、θ=0/π/2/π 和固定种子角度，对照显式矩阵 | test_pauli_rotation.cpp `[T08]` |
| T09 | 已实现 | 通过：固定 Julia v0.9.2 精确 fixture；固定种子的 2–12 wire Clifford+PauliRotation 电路与独立 dense statevector 对照 | test_propagation.cpp `[T09]` |
| T10 | 已实现 | 通过：先 canonicalize/merge 再按阈值截断、精确相消删除、Julia 截断 fixture | test_propagation.cpp `[T10]` |
| T11 | 已实现 | 通过：严格小于阈值才删除、weight 上限边界、无门不截断、no-op 门、期望误差 L1 界 | test_propagation.cpp `[T11]` |
| T12 | 已实现 | 通过：max_terms 预扩展拒绝、size_t 计数溢出、NaN/Inf、负阈值、非法 wire；存储溢出另由 T05 覆盖 | test_propagation.cpp `[T12]`；test_pauli_sum.cpp `[T05]` |
| T13 | 已实现 | 通过：全零及子集 BasisState、X/Y 零 overlap、Z 符号与偶奇 parity | test_propagation.cpp `[T13]` |
| T14 | 已实现 | 通过：固定实系数 Hamiltonian、重复项 canonicalize、Identity、负系数与多测量返回 | test_propagation.cpp `[T14]` |
| T15 | C++ 独立传播已实现 | 通过：近似下每个 observable 独立传播；PennyLane 不支持测量/初态的拒绝归入 M3，尚未运行 | test_propagation.cpp `[T15]`；M3 待验收 |
| T16 | 仅插件发现脚手架 | editable 安装后 qml.device 发现通过；正式 wheel/干净环境完整验收待 M6 | tests/test_scaffold.py |
| T17–T20 | 未实现（M3） | 未运行；execute 明确抛 NotImplementedError | 待实现 |
| T21–T31 | 未实现（M4） | 未运行 | 待实现 |
| T32–T34 | 未实现（M5） | 未运行 | 待实现 |
| T35–T36 | 工程/许可文档部分完成 | 本地 Release wheel 构建通过；发布平台与完整许可审查待 M6 | 构建脚本/CI/reference README |

T01–T06 测试文件位于 cpp/tests。随机失败上下文包含固定 seed、样本与宽度/输入；1,600 组独立 oracle 乘积及 500 组相位结合律。浮点归约按各词插入顺序，重排测试用精确二进制系数；十进制消去 fixture 使用固定顺序与补偿参考，不承诺任意重排 bitwise 相等。

## 最近本地验证

被测代码修订：`2484f9d9326f546a4ab483f16568b0099ef92550387f3899f3178ebf64f86a20`。验证发生在该提交对应的整改工作区；随后构建依赖精确固定并重新构建 wheel/native、重跑 pytest。远端诊断后的断言括号修正与 `.python-version` minor 选择基于 `507560a` 工作区，再运行完整门禁（18 CTest、5 pytest、全部静态检查）通过；clang-format18 与 lock 检查同样通过。下列记录只对应这份源码，不使用历史测试数量推断未来修改通过。

环境：macOS 27.2.1 (26B131)、arm64；完整门禁 build/test 使用 Homebrew Clang/LLVM 23.1.6；既有 core-test/core-test-sanitized 缓存使用 Apple Clang 21.0.0。CMake 4.5.1、Ninja 1.13.2、Catch2 3.16.1；uv 0.11.24、Python 3.13.18、PennyLane 0.45.1、nanobind 3.1.0、pytest 9.2.0、Ruff 0.17.6、NumPy 2.5.5。隔离构建依赖固定 scikit-build-core 1.1.2、nanobind 3.1.0，不作为额外运行时依赖。

| 命令/检查 | 结果 |
|---|---|
| 新增存储回归测试，重新构建后运行 | 修复前 4 类测试按预期失败，修复后通过 |
| 新增 native Python 调用测试 | 新绑定前 1 失败/4 通过；强制重建后 5 通过 |
| ./scripts/check.sh | 通过：强制 editable native 重建、Ruff、clang-format、clang-tidy、18 CTest、5 pytest |
| ./scripts/check-core.sh core-test core-test-sanitized | 两个 preset 均 configure/build/test 后 18/18 通过；ASan/UBSan 无报告 |
| ./scripts/check-core.sh core-test-release | configure/build/test 后 18/18 通过（Homebrew LLVM 23.1.6） |
| uv build --wheel | Release wheel 构建通过（本地，不作为 wheel 发布矩阵验收） |
| clang-format 18.1.8 --dry-run --Werror（所有 C++） | 通过；本地 LLVM 23 格式与 CI 18 基线一致 |
| git diff --check / uv lock --check | 通过 |
| Linux x86_64 / macOS arm64 远端 CI | [run 46809222601](https://github.com/espREssOOOHHH/pennylane-pauliprop/actions/runs/46809222601)，被测代码 `3907eb6f3672182761e45aba9410dda7eb7034601a74d021e5c032a66a3cd477`：Linux quality、macOS arm64 quality、独立 Linux ASan/UBSan 三项全部通过；2026-12-02 12:27（Asia/Shanghai）通过 Edge 登录页面核实 |

### M2 本地验收（2026-12-02，feature 工作区）

本次测试针对 feature 工作区中 T07–T15 的实现；工作区基线为 `d00b1e8`（用户合入 develop 后的本地快进），同一已测源码随本次 feature 提交固化。环境为 macOS 27.2.1（arm64）、Homebrew LLVM 23.1.6（完整门禁）、Apple Clang 21.0.0（ASan/UBSan preset）、CMake 4.5.1、Ninja 1.13.2、Catch2 3.16.1、Python 3.13.18、uv 0.11.24。

| 命令/检查 | 结果 |
|---|---|
| `source scripts/dev-env.sh && ./scripts/check.sh` | 通过：native editable 重建、Ruff、clang-format、clang-tidy、35/35 CTest、5/5 pytest |
| `cmake --preset core-test-sanitized && cmake --build --preset core-test-sanitized && ctest --preset core-test-sanitized` | 通过：35/35 CTest；ASan/UBSan 无报告 |
| 固定 Julia propagation fixture（exact 与 `min_abs_coeff=0.2`） | 通过：逐词系数及全零初态 expectation 对照 |
| 固定 seed 的 mixed-gate dense oracle | 通过：2–12 wires，Clifford 与 PauliRotation 随机组合，对照独立 statevector |
| `git diff --check` | 通过 |
| Linux x86_64、macOS arm64 质量检查与 Linux ASan/UBSan 远端 CI | 首次运行 [46815323105](https://github.com/espREssOOOHHH/pennylane-pauliprop/actions/runs/46815323105) 的 Linux 质量 job 暴露 LLVM18/Catch2 `REQUIRE` 比较分解误报；括号修正提交 `fee79867b0ed448abc425411bd4c004b7fcf3d82b0abaa349afd390159a2f005` 后，[46816476917](https://github.com/espREssOOOHHH/pennylane-pauliprop/actions/runs/46816476917) 三项全部通过 |

本地与远端 CI 均已通过。T15 的 PennyLane 拒绝行为在 M3 设备适配验收，不计作本阶段已通过。

远端兼容修正记录：macOS 的 uv 0.11.24 无法取得本机指定的 Python 3.13.18，故 `.python-version` 改为 3.13，与 setup-python 的 minor 基线一致；Linux LLVM18 对 Catch2 3.4 的 REQUIRE 比较分解误报 chained-comparison，使用括号明确布尔表达式，保留该检查启用。修正后两平台的完整检查均通过。Linux 本轮依赖安装耗时5分11秒，实际质量检查40秒。

## 上游参考与已知成本

开发专用环境位于 reference/julia，固定 Julia 1.12.7、PauliPropagation.jl v0.9.2（26d7f2d33c0ee986c876727901f7e196b08c55e8）和 JSON 0.21.4，完整传递依赖见真实生成的 Manifest。该环境不进入生产依赖。

实际 instantiate/export 使用隔离 depot `/tmp/pauliprop-julia-depot` 和 `/tmp/julia-1.12.7/bin/julia`；命令为 `JULIA_DEPOT_PATH=/tmp/pauliprop-julia-depot JULIA_NUM_THREADS=1 /tmp/julia-1.12.7/bin/julia --startup-file=no --project=reference/julia reference/julia/export_fixtures.jl`。首次实例化加 `-e 'using Pkg; Pkg.instantiate()'`，可移植复现步骤见 reference/julia/README.md。

16 对代数、4 组跨 limb、RX/RY/RZ/CNOT 逐门无损/截断系数和 expectation，以及 RY(0)/X 零值非零梯度已成功导出；全电路与逐门结果相等，梯度与 parameter shift 相符。三个独立进程输出字节一致（fixture SHA256 `aabac73b383aef629b6ff4ed30f58d67869cc6db6b1c0cd85fa608735f2c9ce5`），Project/Manifest 摘要不变；保留上游 Apache-2.0 LICENSE，固定源码无 NOTICE，未直接复制实现源码。逐门传播数据现由生成的 C++ 测试在两种存储后端执行；零 primal/非零梯度数据仍是 M4 的参考，不代表当前已支持微分。

Sorted dirty add 为同步拒绝溢出而扫描同词累加；dirty size 会构造规范化 snapshot。规范化后 for_each_term 不复制词；Hash 遍历顺序未指定。M2 基础 Release scaling benchmark 与本机原始数据见 benchmarks/README.md；Sorted 是显式选用的参考后端，默认传播已改为 Hash。宽度特化与完整工作区预算属于 M5。

## 下一步

1. 管理员配置 main/develop 的 PR、必需检查和审查保护；本次整改与 CI 已推送并核实。
2. 完成 M2 审计整改验收后进入阶段二 M3：把 C++ propagation API 接入 PennyLane Device，完成 QuantumScript 预处理、observable/wire 转换、批量执行，并测试不支持操作的显式拒绝；再对照 `default.qubit` 完成端到端验收。

PennyLane 设备执行与原生微分引擎尚未实现。有限 shots、通用噪声、GPU 与二阶导数仍不属于 v0.1。

## M2 审计整改（2026-12-02）

审计逐项处置见 [工程记录](docs/research/2026-12-02_audit-remediation.md)。当前更改位于 feature 工作区；被测代码修订为 `3bfb9fd`；完整门禁在该代码的提交前同内容工作区运行，通过后提交未再修改源码。M2 核心已实现，M2 整改本地验证进行中，M3 的 PennyLane default.qubit/T09、Python T15、设备执行及异常转换仍待实现。

| 检查 | 本次结果 |
|---|---|
| `cmake --preset core-test && cmake --build --preset core-test && ctest --preset core-test` | 39/39 通过；新增 cross-limb 后由完整门禁覆盖 40/40 |
| `cmake --preset core-test-sanitized && cmake --build --preset core-test-sanitized && ctest --preset core-test-sanitized` | 40/40 通过，无报告 |
| Release benchmark | 单次 2k–16k 原始数据在 benchmarks/README.md |
| `python3 scripts/generate_julia_fixture.py --check` | 生成文件与 JSON 一致 |
| `source scripts/dev-env.sh && ./scripts/check.sh` | 通过：clang-format、clang-tidy、Ruff、native 重建、40/40 CTest、5/5 pytest |
| [CI run 46819608670](https://github.com/espREssOOOHHH/pennylane-pauliprop/actions/runs/46819608670) | `1b3436d7`：Linux x86_64 quality、macOS arm64 quality、Linux ASan/UBSan 三项成功 |
