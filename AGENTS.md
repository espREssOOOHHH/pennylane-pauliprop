# 开发规范

开始工作前阅读 [CONTEXT.md](CONTEXT.md) 与唯一有效的设计契约 [docs/SDS.md](docs/SDS.md)。SDS 的 MUST/SHOULD/MAY 分别表示必须/应当/可以；发现契约矛盾时先补回归测试，在 [docs/adr/](docs/adr/) 记录决策，再同步实现与 SDS。当前里程碑、验收状态和下一步只记录在 CONTEXT 中。

## 分支与授权

| 分支 | 用途 | 来源 | 集成目标 |
|---|---|---|---|
| `main` | 已发布的稳定历史 | 永久分支 | 接收 release/hotfix PR |
| `develop` | 日常开发集成 | 初次从 main 创建，之后永久保留 | feature/release 的来源 |
| `feature/yyyymmdd-featdescription` | 功能、重构、基建、文档和里程碑 | 最新 `origin/develop` | PR 到 develop |
| `release/**` | 选定发布范围后的稳定化、版本、打包和文档 | develop 发布截点 | PR 到 main，再回合 develop |
| `hotfix/**` | 已发布版本的紧急修复 | main 上适用的发布版本 | main、develop 及受影响的活动 release |

- feature 日期使用 Asia/Shanghai 当地日期，描述用简短小写英文及连字符，例如 `feature/20261202-dev-guidelines`。release/hotfix 示例为 `release/v0.1.0`、`hotfix/v0.1.1-pauli-phase`，星号表示分支族。
- 独立新任务从最新 develop 开始；明确指定已有分支的后续修改继续该分支，不自动另建、改名、rebase 或 reset。
- release 只接收稳定化和发布准备，新功能继续 develop。验证后经 PR 合入 main，标记版本，再将修复回合 develop。hotfix 同样传播到 develop 和受影响 release，适用时标记 patch 版本。
- main/develop 应配置 PR、审查和必需 CI 检查保护；不得直接向 main 推送普通功能。保护是否真正启用以仓库设置为准，未配置须在 CONTEXT 标为待办。
- 实现、commit、push、merge 是分别授权的动作。仅审查的任务保持只读；仅在任务或已明确建立的工作流授权后 commit/push，完成工作本身不自动授权发布或合并。禁止未经明确要求 force push、改写共享历史或合并分支。
- 任何 Git 操作前检查当前分支、工作区、暂存区和 upstream；保留无关改动。提交只含任务相关文件，不提交构建产物、虚拟环境、缓存、密钥或个人配置。远端提交使用 SSH。

## TDD 与数值契约

- 行为修改先写可重复的失败测试，确认因预期缺失失败，再实现并重跑。测试独立验证行为，避免复制被测公式。C++ 使用 Catch2/CTest，测试名及 `[Txx]` tag 追踪 SDS；Python 使用 pytest。随机测试固定 seed，并捕获 seed、宽度及输入以便复现。不得随意放宽容差以消除失败。
- C++20 核心 `pauliprop_core` 独立于 Python、PennyLane、nanobind 和 Julia；依赖方向为代数 → 存储 → kernel/传播 → 微分 → runtime，Python 对象只出现在绑定和 Python 包边界。
- PauliWord 支持 1/2/4/8 个 64-bit limbs、最多 512 wires。wire 0 为 limb 0 的 bit 0；`P(x,z)=i^popcount(x&z) X^x Z^z`，乘法保留 `±1/±i` 相位。wire 标签、字符串和 PennyLane basis 顺序必须显式映射。
- Heisenberg 传播按 Apply → Merge → Truncate。默认 FP64、单线程、确定性、无损。Hash/Sorted 的逻辑 size、维度、累加、规范化与截断契约一致。拒绝非有限输入和累加溢出，失败不得留下部分修改。梯度 support 不得仅按当前非零 primal 系数删除。
- 资源耗尽、不支持的操作显式报错；不得静默切换后端、忽略噪声、伪造采样或 clamp expectation。v0.1 不支持有限 shots、sample/counts/state/density matrix、任意 StatePrep、中途测量、通用噪声、GPU 和二阶导数；扩展前先更新设计及验收测试。

## C++ 工程约定

- 使用值类型和 RAII；所有权明确，借用指针/引用不延长生命周期。避免裸 owning pointer；资源通过析构自动释放。公开遍历接口说明分配、顺序和失效条件。
- 头文件独立可编译，直接包含所用标准设施；保持 const-correctness，不依赖传递 include。命名与现有代码一致，避免不必要的模板、继承、虚分派或抽象层。
- 公开入口校验范围、维度、枚举和数值不变量，内部热路径只在已建立前置条件下省略重复检查；省略理由须明确。只为真正不抛异常的操作声明 noexcept。
- 对可能失败的修改明确异常保证；验证失败保持原值。浮点归约顺序和误差契约必须可解释，不承诺任意重排后的 bitwise 相同。
- 全部 C++ 使用 `.clang-format` 的 LLVM 风格与 `.clang-tidy`；确有误报时仅做带原因的最小 NOLINT。Python 使用 Ruff lint/format。

## 构建与验证

依赖使用 `pyproject.toml`、`uv.lock`、`Brewfile` 管理；同步使用 `uv sync --locked --group dev`。完整门禁为 `source scripts/dev-env.sh` 后运行 `./scripts/check.sh`，脚本必须重新构建 native 扩展再执行 Python 集成测试。工具版本基线见 README。

纯 C++ 检查必须依次 configure、build、test；只有对应构建成功后才能报告测试通过：

```sh
cmake --preset core-test
cmake --build --preset core-test
ctest --preset core-test

cmake --preset core-test-sanitized
cmake --build --preset core-test-sanitized
ctest --preset core-test-sanitized
```

核心改动执行普通核心测试；位操作、内存、并发和资源生命周期改动再执行 ASan/UBSan。并发改动在支持的编译器和平台上运行 `./scripts/check-core.sh core-test-tsan`。优化性能用 Release 配置，不以 Debug 数据作性能结论。静态分析或编译成功不等于测试通过；本地通过不等于远端 CI 或其他平台已验证。

## 文档与验收

接口、精度、截断、梯度等语义改变时同步更新 SDS、测试及 README，并在 `docs/adr/` 解释重要决定和备选。调研及记录文件用日期开头、下划线分隔的简短名称；活跃 SDS 的固定路径例外。

CONTEXT 保留每项 T 编号的实现、验证和测试位置，记录被测 commit 或明确的工作区状态、OS/架构、编译器/依赖版本、命令及通过/失败/未运行结果。区分本地、远端和待验收内容；历史测试数量不能代表当前修订通过。
