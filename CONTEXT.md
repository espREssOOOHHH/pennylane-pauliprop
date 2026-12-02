# CONTEXT.md

最后更新：2026-12-02（Asia/Shanghai）

## 项目与开发约定

- 项目：PennyLane PauliProp，C++20 稀疏 Pauli 传播模拟器；设计基线见 [`docs/research/2026-12-01_sds.md`](docs/research/2026-12-01_sds.md) 和 [`docs/research/2026-12-01_research-plan.md`](docs/research/2026-12-01_research-plan.md)。
- 当前大阶段：阶段一「基础内核与工程基线」（M0–M2）。
- 分支模型：`main`、`release`、`feat-yyyymmdd-featdescription`。当前工作分支：`feat-20261202-dev-guidelines`，从 `origin/main` 创建。

## 已完成

- M0 工具链与仓库脚手架：C++20/CMake/nanobind、Python 包和 PennyLane 插件注册、LLVM clang-format、clang-tidy、Ruff、Catch2/CTest、pytest、统一检查脚本和 CI。
- M1 首批核心实现（SDS T01–T06）：
  - 固定宽度 PauliWord 编码，支持 1/2/4/8 limbs，即最多 512 wires；明确 wire 0 与 Pauli 相位约定。
  - Pauli 乘积及 `±1/±i` 相位、对易、weight、字符串序列化和任意 wire label 映射。
  - HashPauliSum 与 SortedPauliSum 的重复项累加、规范化、查找、相消和稳定排序。
  - T01–T06 Catch2 测试覆盖显式矩阵对照、随机代数性质、limb 边界、wire 重映射和容器一致性。
- CMake 可单独构建 C++ 核心，不要求 Python/nanobind；提供普通核心测试和 ASan/UBSan 测试 preset。

## 最近验证

- `./scripts/check.sh`：Ruff lint/format、clang-format、clang-tidy、7 项 CTest、3 项 pytest 全部通过。
- `cmake --preset core-test-sanitized`、构建及 `ctest --preset core-test-sanitized`：7 项测试通过。
- 这组结果验证当前本地开发环境；Linux/macOS CI 矩阵仍需以远端 CI 实际运行结果确认。

## 下一步

继续阶段一 M2，采用测试先行完成 SDS T07–T15：

1. Clifford 单/双 wire Pauli 映射及逆门性质。
2. PauliRotation 传播，与显式矩阵核对并覆盖 `θ=0, π/2, π`。
3. Apply → Merge → Truncate 顺序、阈值边界、初态 overlap、Hamiltonian expectation 与传播诊断。
4. 资源上限和非法输入的明确失败路径；用固定 fixture 与 PennyLane/default.qubit 或 Julia 参考结果核对。

## 当前边界

尚未实现电路传播、截断/资源统计、期望值执行、PennyLane Device 执行或微分引擎。它们是后续里程碑，不应仅凭现有代数测试宣称已支持。有限 shots、通用噪声、GPU 和二阶导数仍不属于 v0.1 范围。
