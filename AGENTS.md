# AGENTS.md

本文件规定 `pennylane-pauliprop` 仓库内开发、测试、提交和文档维护的基本要求。功能与数值语义以 [`docs/research/2026-12-01_sds.md`](docs/research/2026-12-01_sds.md) 为准；SDS 中的 MUST/SHOULD/MAY 分别按必须/应当/可以理解。若实现发现 SDS 存在矛盾或遗漏，先新增测试并记录设计决策，再调整实现和文档，不要静默改变契约。

## 分支与提交

- 分支分为 `main`、`release` 和功能分支。功能分支命名为 `feat-yyyymmdd-featdescription`，日期使用 Asia/Shanghai 当地日期，描述使用简短小写英文和连字符，例如 `feat-20261202-dev-guidelines`。
- 新开发先从最新 `origin/main` 创建功能分支。不得直接在 `main` 或 `release` 上开发或提交；除非用户明确要求，不要创建、更新或合并 `release` 分支。
- 一项工作完成并通过适用检查后，在对应功能分支提交，并推送到同名 `origin` 分支。提交只包含本任务相关文件，提交说明简洁并说明变更目的。禁止未经明确要求执行 force push、改写共享分支历史或合并到 `main`/`release`。
- 推送前确认分支名、暂存区和提交内容；不要提交构建目录、虚拟环境、缓存、密钥或个人配置。

## TDD 与测试追踪

- 新增行为先写可重复的测试，再运行测试确认其因预期缺失而失败；实现满足测试后重跑，并保留能防止回归的边界测试。避免只测试实现细节。
- SDS 验收矩阵中的 T 编号是测试追踪依据。C++ 核心测试放在 `cpp/tests/`，使用 Catch2 并由 CTest 发现；Python 测试放在 `tests/`，使用 pytest。随机测试必须使用固定 seed；容差遵循 SDS 的数值基线，不因失败而随意放宽。
- 每项功能按 SDS 的阶段和里程碑推进。阶段一当前从 M1 的 T01–T06 开始；继续实现传播前，应为 M2 的 T07–T15 编写测试。
- 提交前运行 `./scripts/check.sh`。C++ 核心变更还应运行 `ctest --preset core-test`；位操作、内存、并发或资源生命周期变更应运行 `ctest --preset core-test-sanitized`。不要把静态分析、格式检查或编译成功当作单元测试通过。

## 架构与 C++ 约定

- 使用 C++20。核心目标 `pauliprop_core` 不依赖 Python、PennyLane 或 nanobind；Python 边界集中在 nanobind bindings 和 `python/pennylane_pauliprop/`。
- 核心依赖方向遵循 SDS：代数 → 存储 → kernel/传播 → 微分 → runtime。不要让核心类型持有 Python 对象；避免引入 Julia、Lightning 或 GPU 运行时依赖。
- PauliWord 使用 1、2、4、8 个 64-bit limbs，最多 512 wires。内部 wire 0 是 limb 0 的 bit 0。冻结的约定为 `P(x,z)=i^popcount(x&z) X^x Z^z`；相乘必须保留正确的 `±1/±i` 相位。序列化、wire label 映射和 PennyLane basis 顺序之间必须显式转换，不能假定标签连续或端序相同。
- 传播使用 Heisenberg picture，并按 Apply → Merge → Truncate 执行。默认 FP64、单线程、确定性、无损计算；截断和近似梯度必须显式配置并报告语义。资源耗尽或不支持的操作要明确报错，不得静默切换后端、忽略噪声、伪造采样结果或 clamp expectation。
- Hash 与 Sorted Vector 容器都必须满足 PauliSum 的累加、规范化、查找和相消语义。梯度实现不得仅根据当前非零系数删去结构上可能产生导数的 Pauli 词。
- v0.1 不包含有限 shots、sample/counts/state/density matrix、任意 StatePrep、中途测量、通用噪声、GPU 或二阶导数。扩展这些范围前先更新 SDS 和验收测试。

## 格式、静态检查与工具链

- 所有 C++ 文件遵循仓库 `.clang-format` 的 LLVM 风格；运行 `clang-format`，不要手工绕过格式检查。
- C++ 静态分析使用仓库 `.clang-tidy` 配置的 `bugprone`、`performance`、`portability`、`readability` 检查。确有测试宏等误报时使用范围尽可能小且带原因的 `NOLINT`，不要因此关闭整类检查。
- Python 由 Ruff lint 和 Ruff format 管理。依赖通过 `pyproject.toml`、`uv.lock` 和 `Brewfile` 管理；变更依赖时同步更新锁文件。
- 日常命令：`source scripts/dev-env.sh`、`uv sync --group dev`、`./scripts/check.sh`。纯 C++ 环境可用 `core-test` preset；ASan/UBSan 用 `core-test-sanitized` preset。
- CMake/CTest、pytest、静态检查和 CI 必须保持一致。平台支持以 CI 实测为准；不能只因本机通过就宣称 Linux/macOS 矩阵已验证。

## 文档维护

- 对外行为、接口、精度、截断或梯度语义改变时，同步更新 SDS、测试和相关 README；新增实现决策时记录原因及备选方案。
- 每完成一个可验收的里程碑，更新 [`CONTEXT.md`](CONTEXT.md)：写清已完成的 T 编号、验证结果、所在分支和下一步。SDS 是设计契约，CONTEXT 是当前进度快照，两者用途不同。
