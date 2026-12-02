# PauliPropagation.jl C++ 移植调研与开发规划

- 日期：2026-12-01
- 状态：调研结论已整理；活跃设计契约已迁移至 [SDS](../SDS.md)，设计修订见 [ADR](../adr/)
- 目标项目：pennylane-pauliprop，核心库暂定名 libpauliprop
- 范围：只研究 Julia PauliPropagation.jl；NVIDIA cuPauliProp 不纳入项目

## 摘要

项目目标是以现代 C++ 独立实现 Pauli Propagation 核心，并通过 nanobind 和 PennyLane 的现代 Device API 提供 Python 设备插件。Julia 只作为算法参考与数值验证环境，不作为运行时依赖。首期面向 CPU、解析期望值和 PennyLane 电路工作流；GPU、有限 shots、任意量子态输出及噪声传播留待后续评估。

当前调研建议以 PauliPropagation.jl v0.9.2、commit 26d7f2d 为移植参考基线。v0.7 引入的 VectorPauliSum、多线程与缓存，v0.8 的 Rewind Gradient 和融合内核，以及 v0.9 的 MultiPauliSum、宽整数编码和 Clifford 优化，都会影响数据结构与接口设计。不要从旧版本代码结构直接推导 C++ 架构。

## 关键技术结论

### 模块边界

- Python 包负责 PennyLane Device API、QuantumScript 转换、预处理、参数索引映射和结果嵌套。
- 独立 C++ 库 libpauliprop 负责 Pauli 数据结构、传播、截断、统计和微分；Python 绑定只暴露稳定的批量接口。
- 两者可以共同发布，但 C++ 核心不应依赖 PennyLane，也不应与 Python 插件形成架构耦合。
- C++ 高频内核使用模板、Concepts、std::variant 或静态分发，避免在每个 Pauli 项上做虚函数分发。

### Pauli 数据结构

- PauliWord 使用二进制辛表示，即 x/z 两组 bitmask，并以多 limb 模板支持超过 64 qubits。
- 对易检查可由辛内积和位操作实现；Pauli 乘法还必须保留正确的复相位/符号约定，不能只做 XOR。
- HashPauliSum 与 SortedPauliSum 都列为 P0：Hash 版本便于建立参考正确性实现，排序向量版本用于顺序访问、归并和缓存局部性。
- Sharded SortedPauliSum 列为 P1；GPU 存储列为后续扩展。
- 编码性能不预设结论：应比较二进制辛表示与 Julia 风格交错双位编码。

### 传播规则

采用 Heisenberg picture，从最终 observable 开始沿电路逆序传播。对全零初态，最终 PauliSum 中仅 I/Z 项对期望值有贡献。

Pauli Rotation 的传播分支为：与生成元对易时保持原项；反对易时产生 cos(theta) 原项和带正确相位的 sin(theta) partner 项。Clifford 门使用不分支的专用映射内核，不转为通用矩阵计算。

标准流水顺序定为 Apply → Merge → Truncate。先合并再截断与先截断再合并会产生不同结果，融合内核不得在未声明的情况下改变该语义。

### 存储与性能

Hash Map 的查找和插入简单，但内存占用高、缓存局部性较差且并行合并复杂。Sorted Vector 适用于批量归并和线程分区。实现中应复用传播 workspace 和缓存，减少热路径分配及数据复制。

Benchmark 需区分 Julia JIT 编译时间与稳态时间，并统一门序列、浮点精度、截断顺序、线程数和误差目标。建议覆盖 Random Clifford、Clifford+T、TFIM、QAOA、Hardware Efficient Ansatz、QCNN 和 noisy variational circuits；规模从 16 至 256 qubits，按电路与截断策略选择可执行组合。

### 梯度方法

推荐实现顺序是 Forward AD → 最小 Cached Reverse AD → Rewind Gradient。

- Forward AD 传播系数和切向量，提供 JVP，也为其他梯度引擎提供独立校验路径。
- Cached Reverse AD 保存中间算符或传播图，可通过局部 Jacobian 转置扩展到噪声通道和固定截断图；代价是更高内存占用，可研究 checkpointing。
- Rewind Gradient 通过逆向重建中间算符降低内存需求，适合 unitary propagation；有损截断时属于近似梯度，原版方式不支持噪声。
- Parameter-shift 和 central finite-difference 可先由 PennyLane gradient transforms 提供，作为用户兼容性及数值对照基线。
- 不应宣称普通 nanobind 调用自动支持 diff_method=backprop；应通过 PennyLane 的设备梯度/Jacobian Product 接口接入。

必须重点检查稀疏支持集遗漏梯度的边界情形。例如 f(theta) = -sin(theta) 在 theta=0 时函数值为 0、梯度为 -1；若仅按当前非零系数初始化 Dual 支持集，会丢失梯度路径。应覆盖全零参数、特殊旋转角、系数抵消、共享参数累加、截断阈值穿越等场景。这是待验证风险，不据此断言 Julia 存在缺陷。

### 截断与误差

建议按优先级实现 min_abs_coeff 和 max_weight（P0），随后 max_terms、min_rel_coeff（P1），再评估 max_freq、max_sins、自定义策略（P2）。当前 Julia 中部分截断条件受具体存储后端限制，移植时应核对对应版本的实现。

传播统计至少包括 peak_terms、generated_terms、merged_terms、discarded_terms、discarded_l1 和 discarded_l2_squared。对 unitary propagation 可研究期望值误差的保守界；经验估计必须标记为经验值，不能作为严格界，也不能直接视为梯度误差界。

Gradient-aware truncation 是研究方向，不是 MVP 的强制能力：反向传播阶段才得到的梯度信息不能无条件用于此前的普通前向传播。

## PennyLane v0.1 建议范围

| 能力 | v0.1 建议 |
| --- | --- |
| 主要测量 | qml.expval(Pauli)、固定系数 Hamiltonian |
| 复合 observable | qml.sum、qml.prod、qml.s_prod 中可转换为实系数 PauliSum 的表达式 |
| shots | 仅 shots=None |
| wires | 支持自定义 wire 标签 |
| 电路批处理 | 支持；参数广播由 PennyLane preprocessing 展开 |
| 初态 | 支持全零态和 BasisState；任意 StatePrep 暂缓 |
| 梯度基线 | parameter-shift、finite-diff |
| qml.var / qml.probs | 后续评估；qml.probs 受输出大小 2^k 限制 |
| state、density_matrix、sample、counts | v0.1 不支持 |
| finite shots、mid-circuit measurement | v0.1 不支持 |
| GPU、一般噪声通道 | 后续阶段 |

## 四阶段实施规划

以下阶段将 SDS 的 M0–M6 工作包合并成四个可验收阶段；各阶段按前一阶段的验收结果推进。工作量是单人粗略估算，不是交付承诺，整体仍按约 3–5 个月规划。

| 阶段 | 范围与主要产物 | 验收门槛 | 粗略估算 |
| --- | --- | --- | --- |
| 一：基础内核与工程基线 | M0–M2。锁定依赖与上游 fixture；完成 C++20/CMake/nanobind 构建、Pauli 编码与代数、Hash/Sorted 容器、Clifford 和 Pauli Rotation 传播、截断、期望值及诊断统计。 | T01–T15；Pauli 代数与显式矩阵一致；传播与固定版本 Julia fixture 一致；Catch2/CTest、ASan/UBSan 可用；代码格式和静态检查进入日常开发。 | 3–5 周 |
| 二：PennyLane 设备与精确执行 | M3。完成 Device 插件注册、QuantumScript 预处理/序列化、wire 与参数映射、批量执行、observable 解析，以及 PennyLane parameter-shift/finite-diff 接入。 | T16–T20；端到端 QNode 和 VQE 示例可运行；与 default.qubit 的期望值及梯度基线一致；不支持的操作明确报错。 | 1–2 周 |
| 三：原生一阶微分 | M4a–M4b。先实现 Forward AD/JVP 和 Cached Reverse/Jacobian/VJP，再实现显式 opt-in 的 Rewind 近似梯度及语义诊断；覆盖 Autograd、JAX（非 JIT）和 Torch 接入。 | T21–T31；零系数、特殊角度、共享参数、截断边界等 fixture 通过；Forward、Reverse、有限差分及 PennyLane 结果互相核对；Exact/LocalTruncated/ApproximateRewind 语义不混用。 | 3–5 周 |
| 四：性能、跨平台验证与发布 | M5–M6。实施并行、融合/归并优化和 workspace 复用；完成基准、wheel、示例、用户文档、许可证/NOTICE 与支持矩阵。 | T32–T36；全部 P0 验收通过；Linux/macOS 目标 CI 通过；性能报告可复现且无数值退化；公开限制和梯度语义。 | 3–6 周 |

GPU、有限 shots、通用噪声传播和二阶导数仍属于 SDS 的 P1/P2，不纳入这四个 v0.1 阶段。若阶段一发现 Pauli 编码、传播语义或梯度结构支持存在未解决问题，应先完成 PoC 与 ADR，再进入上层接口开发。

### 质量门禁与工具

- C++ 统一使用 clang-format 的 LLVM 风格；提交检查对 cpp/ 下的 C++ 文件执行格式校验。现有 .clang-format 已设定 BasedOnStyle: LLVM。
- C++ 静态分析使用 clang-tidy，按仓库 .clang-tidy 启用 bugprone、performance、portability 和 readability 检查。
- Python 使用 Ruff 做 lint 与格式校验；pytest 承载 Python 单元和集成测试。
- C++ 使用 Catch2 编写单元测试并由 CTest 发现/运行；阶段一先覆盖代数，之后按 SDS 的 T01–T36 增量补齐。
- 变更的退出标准是本地检查脚本与 CI 中的静态检查、构建和测试全部通过。ASan/UBSan 在核心内核阶段启用；Benchmark 只用于性能变更，不代替正确性测试。
- 已配置 LLVM 风格、clang-tidy、Ruff、Catch2/CTest、pytest、本地统一检查脚本与 CI 工作流。测试覆盖进度与本地/远端验证状态见 [CONTEXT](../../CONTEXT.md)，按 SDS 验收编号逐项扩充。

## 验证规划

| 验证层 | 覆盖 | 对照 |
| --- | --- | --- |
| Algebra | Pauli 乘法、相位、对易、weight | 显式矩阵 |
| Propagation | 逐门传播、合并、截断 | PauliPropagation.jl 固定版本 |
| Expectation | 随机电路、Hamiltonian | PennyLane default.qubit |
| Gradient | Jacobian、JVP、VJP、零系数边界 | PennyLane、Forward AD、中心差分 |

PauliWord 需覆盖 63/64/65、127/128/129 等 limb 边界。性能报告需记录前向和梯度耗时、峰值内存、Pauli 项峰值、吞吐、期望值误差、梯度相对 L2 误差、最大绝对误差、方向余弦和优化后的 loss。

## 风险与未决事项

1. Rewind Gradient 对截断支持集和零系数路径敏感；先用 Forward AD / Cached Reverse 建立独立验证路径。
2. Hash 与 Sorted Vector 的性能优势受电路、项数、合并比例和内存带宽影响，必须 benchmark。
3. 精确传播最坏仍可能出现指数级 Pauli 项增长；qubit 数不能单独代表计算复杂度。
4. 研究回答指出原项目许可证为 Apache-2.0，并称可在保留许可、版权和修改说明的条件下移植。实际复制源码前仍需核验目标 tag 中的许可证文本、NOTICE 和文件头要求。
5. 本轮未逐文件审计 Julia 仓库，也没有数值 PoC 或性能基准；本文的接口、优先级和新梯度引擎均属于建议设计。
6. SDS 已给出 Python/C++ 批量接口、失败类别、IR 字段、精度、截断、结果 shape 和梯度语义的初始契约；这些仍须通过 M0–M4 的 PoC、固定版本 PennyLane 集成验证和 Julia 对照确认。

## 参考资料

- [PauliPropagation.jl v0.9.2](https://github.com/SparqleSim/PauliPropagation.jl/tree/v0.9.2)
- [固定 commit 的 gradient.jl](https://github.com/SparqleSim/PauliPropagation.jl/blob/26d7f2d33c0ee986c876727901f7e196b08c55e8/src/gradient.jl)
- [Propagation API](https://sparqlesim.github.io/PauliPropagation.jl/stable/api/Propagation/)
- [Pauli 数据类型 API](https://sparqlesim.github.io/PauliPropagation.jl/stable/api/PauliDataTypes/)
- [Truncations API](https://sparqlesim.github.io/PauliPropagation.jl/stable/api/Truncations/)
- [Gradients API](https://sparqlesim.github.io/PauliPropagation.jl/stable/api/Gradients/)
- [自动微分示例](https://sparqlesim.github.io/PauliPropagation.jl/stable/examples/8-automatic-differentiation/)
- [Backpropagating Pauli Propagation](https://arxiv.org/html/2607.15184v1)
- [PennyLane Device 插件文档](https://docs.pennylane.ai/en/stable/development/plugins.html)
