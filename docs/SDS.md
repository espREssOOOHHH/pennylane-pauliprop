# Software Design Specification (SDS)

## PennyLane PauliProp：可微分 Pauli Propagation C++ 模拟器

| 文档属性 | 值 |
|---|---|
| 文档编号 | PP-SDS-001 |
| 版本 | 0.2.0-draft |
| 日期 | 2026-12-14 |
| 发布基线 | v0.0.8（含类型化资源错误、共享 VJP 下溢修正和 M12 实验接口；M13 仅设计） |
| 项目暂定名 | `pennylane-pauliprop` |
| C++ 核心库 | `libpauliprop` |
| Device 名称 | `pauliprop.cpu` |
| 算法参考 | PauliPropagation.jl v0.9.2 (`26d7f2d`) |
| PennyLane 兼容基线 | 0.45.1 |
| 最低 C++ 标准 | C++20 |

> 本文为工程设计契约，不是已实现的软件说明。MUST/必须表示验收要求，SHOULD/应表示推荐设计，MAY/可表示可选扩展。P0/P1/P2 表示工程优先级，v0.0.2 的验收范围见 §13.1，v0.0.4 的首发流程见 §13.5。接口草图用于描述语义；实际实现与验证状态见 [CONTEXT.md](https://github.com/espREssOOOHHH/pennylane-pauliprop/blob/develop/CONTEXT.md)。重要设计修订记录在 [adr/](adr/)。本文件是唯一维护中的 SDS。

## 1. 目标、范围与成功标准

### 1.1 目标

基于 PauliPropagation.jl 的算法思想，以 C++20 原生实现稀疏 Pauli 算符传播及其微分算法，通过 nanobind 接入 Python，提供遵循现代 PennyLane Device API 的独立模拟器。运行时不依赖 Julia、JuliaCall、Lightning 或 NVIDIA cuPauliProp。核心库不依赖 Python，可单独构建和测试。

目标应用为 VQE、QAOA、QCNN 和其他依赖期望值及一阶梯度的变分量子算法。性能目标是对具有稀疏传播结构的大规模电路减少内存与计算成本；不保证对任意电路具有多项式复杂度，也不预设 C++ 一定快于 Julia。

### 1.2 功能需求及追踪 ID

| ID | 需求 | 优先级 | 验收位置 |
|---|---|---|---|
| FR-01 | Pauli Word 编码、乘积相位、对易、weight、任意有效 wire 映射 | P0 | T01–T04 |
| FR-02 | Hash 与 Sorted Vector 两类稀疏 PauliSum | P0 | T05–T06 |
| FR-03 | 无噪声 Heisenberg propagation、Clifford、PauliRotation | P0 | T07–T09 |
| FR-04 | 无损计算及 min_abs_coeff/max_weight 截断、统计与资源限制 | P0 | T10–T12 |
| FR-05 | 全零及计算基初态、单个/多个 Pauli 期望值、固定系数 Hamiltonian | P0 | T13–T15 |
| FR-06 | PennyLane 插件发现、预处理、批量执行、参数广播展开 | P0 | T16–T19 |
| FR-07 | PennyLane parameter-shift 和 finite-diff（精确模式） | P0 | T20 |
| FR-08 | 原生 Forward AD JVP、Cached Reverse Jacobian/VJP | P0 | T21–T25 |
| FR-09 | Rewind Gradient，显式近似契约及不适用检查 | P0 | T26–T28 |
| FR-10 | 多 observable、共享参数、梯度返回结构及 Autograd/JAX/Torch 接入测试 | P0 | T29–T31 |
| FR-11 | CPU 多线程、工作区复用与稳态性能测试 | P0 | T32–T34 |
| FR-12 | 安装包、CI、用户文档、许可证与来源记录 | P0 | T35–T36 |
| FR-13a | 固定概率退极化、振幅阻尼及旋转参数的一阶梯度 | P1，v0.0.2 必测 | T37–T39 |
| FR-13b | 新增固定概率单线通道及旋转参数的一阶梯度 | P1，M9 | T45–T49 |
| FR-13c | 固定双线相关 XX 翻转 | P1，M11 | T55–T58 |
| FR-13d | 任意 Kraus/PTM、可训练通道及任意 QubitUnitary | P2 | 独立设计与验收 |
| FR-14a | 小规模计算基概率及其一阶梯度、固定系数 Pauli 和方差 | P1，v0.0.2 必测 | T40–T44 |
| FR-14b | Cached Reverse checkpoint/recompute | P1，M10 条件实施 | T50–T54 |
| FR-14c | FP32 或混合精度 | P2 | 独立精度契约及 benchmark |
| FR-14d | 分片存储及共享传播 | P2 | 由 profiling 决定 |
| FR-M11.5a | FR-14d 子项，输入乘积态 overlap | P1 | T59–T60 |
| FR-M11.5b | FR-14d 子项，Exact Shared Batch Forward | P1 | T61、T63 |
| FR-M11.5c | FR-14d 子项，Exact Shared Batch VJP | P1 | T62–T63 |
| FR-M11.5d | 真实训练与资源验收 | P1 | T64–T65 |
| FR-15 | GPU、Monte Carlo、symbolic surrogate、梯度感知截断、高阶导数 | P2 | 独立提案 |
| FR-16a | Exact Product-State 原生输入 VJP（无 Parameter Shift） | P1，M12 必做 | T66–T67 |
| FR-16b | Shared Joint Input & Weight VJP；每 observable 一次初始传播 | P1，M12 必做 | T68–T69 |
| FR-16c | 可选 PyTorch CPU FP64 一阶可微桥接及经典链式法则 | P1，M12 必做 | T70 |
| FR-16d | 合法乘积态 broadcast 的自动 Shared Dispatch | P1，条件立项 | T71（启用时） |
| FR-16e | 真实融合模型训练、配对性能、完整回归与隔离 wheel | P1，M12 必做 | T72–T73 |
| FR-17a | 32Q 原生 VJP 验证、热点归因与复用决策 | P0，M13-0 必做 | T74 |
| FR-17b | 单次前向的显式共享训练上下文 | P1，M13a 条件启用 | T75–T77 |
| FR-17c | Torch 显式选择复用，保持已有计算图语义 | P1，M13b 依赖 M13a | T75–T77 |
| FR-17d | 严格不相交分区的因子化传播可行性 | P2，M13-R 仅研究 | §14 独立研究记录 |

FR-13 与 FR-14 保留为父级追踪 ID，现有 T01–T44 的编号和验收含义沿用。
v0.0.2 必须通过 T01–T44。M9 及后续扩展独立推进，默认 FP64、单线程、无损，
保留公开 API、测量返回形状、资源异常及 Exact/Local/Rewind 的梯度契约。

### 1.3 非目标

v0.1 不提供有限 shots、sample/counts/state/density_matrix、任意 StatePrep、mid-circuit measurement、动态量子电路、Catalyst/qjit、端到端框架 backprop 或二阶导数。不得将不支持的请求悄悄切换到 statevector、生成伪造采样结果或自动忽略噪声。JAX 的普通非 JIT 一阶梯度属于兼容性测试范围；JIT/vmap 只有在单独验证后才允许宣称支持。固定系数 observable 不包括可训练 Hamiltonian 系数。

### 1.4 验收原则

正确性优先于优化。任何融合内核、并行路径或新存储容器必须通过与参考后端一致的回归测试。没有可信的误差评估时不得宣称近似梯度为精确梯度。对资源耗尽显式报错，不允许隐式改变截断配置。

M12 仅扩展显式共享输入梯度。普通 product_prefix 仍只允许固定输入。通用广播、可训练噪声、二阶微分、GPU 和数据重上传不在范围内。

## 2. 参考依据与设计决策

已核对的上游资料见附录 A。PauliPropagation.jl v0.9.2 是本次选定的可复现算法对照；官方传播文档描述的基本流程为 apply → merge → truncate，且提供专用容器和融合内核。其 rewindgradient 接口要求线性 overlap、仅支持 PauliRotation 类型的可训练门，不支持噪声通道 [S1–S5]。PennyLane 0.45.1 的现代 Device 提供设备预处理、执行配置及设备侧导数接口 [S6–S9]。

| ADR | 决策 | 原因与备选 |
|---|---|---|
| ADR-01 | C++20 + CMake；核心库与 Python 分离 | 可移植、便于测试；暂不强制 C++23/26 |
| ADR-02 | nanobind + scikit-build-core | Python 调用边界集中；pybind11 为备选，ABI/轮子需验证 |
| ADR-03 | Binary symplectic + 多 limb；先验证再优化 | 便于对易；另以交错 2-bit 编码做 benchmark |
| ADR-04 | Hash 为参考，Sorted Vector 为性能路径 | 便于定位数值与性能问题 |
| ADR-05 | 默认无损计算、FP64、单线程 | 不允许默认近似带来的静默误差；性能选项显式开启 |
| ADR-06 | 梯度默认 auto：exact/local 使用 Cached Reverse，JVP 使用 Forward AD | 正确性可证明，Rewind 需独立验证并显式选择 |
| ADR-07 | 近似计算必须声明导数语义 | 截断前后目标不同，不能以同一标签混用 |
| ADR-08 | 多测量默认分别传播 | 近似模式下不可任意合并 observable |
| ADR-09 | 许可拟采用 Apache-2.0 | 上游许可及第三方 NOTICE 须在 M0 核查；保留来源与改动记录 |

## 3. 总体架构与依赖方向

```mermaid
flowchart TD
    Q[QNode / PennyLane transforms] --> D[Python Device]
    D --> P[Preprocessing / Validation]
    P --> S[QuantumScript Serializer]
    S --> B[nanobind batch API]
    B --> E[Circuit IR / Execution Engine]
    E --> G[Gradient Engines]
    E --> K[Propagation Engine]
    G --> K
    K --> T[Truncation / Diagnostics]
    K --> V[PauliSum Storage]
    V --> A[Pauli Algebra]
    K --> W[Workspace / CPU execution]
```

C++ 内部依赖方向：`algebra ← storage ← kernels ← propagation ← differentiation ← runtime`。Python 适配器只通过 bindings 访问 runtime。C++ 禁止依赖 `py::object`/`nb::object` 作为核心类型。数据流：QuantumScript → 合法化 tape → 批量 IR → C++ execution → 结果及导数数组 → Python 还原 PennyLane 结构。每次执行独立持有 workspace，Device 对象不保留上一次模拟的可变状态。

## 4. 数学与数值约定

### 4.1 电路与传播方向

物理电路按输入列表 `U1, ..., UL` 执行，总酉为 `U = UL ... U1`。测量 `O`，初态 `ρ0`。期望值 `f = Tr(ρ0 U† O U)`。

定义传播步骤 t=1…L，门 `Vt = U_(L+1-t)`，`a0` 为 observable 的 Pauli 系数向量，`at = Mt a_(t-1)`，其中 `Mt` 对应 `Vt† P Vt`。实现只存非零或结构性保留项。梯度以传播步骤映射回 IR gate index，再映射到 tape parameter slot；不能直接使用逆序循环索引作为梯度索引。

对于 `U(θ)=exp(-iθG/2)`：若 `[G,P]=0`，保持 P；反对易时 `U† P U = cosθ P + i sinθ GP`。`iGP` 必为带 ±1 符号的 Hermitian Pauli Word。反向传播 `Mᵀ` 等价于同一旋转角取负（仅针对无损酉映射）。角度单位 rad。

### 4.2 Pauli 基底约定

内部 wire index 0…n-1，wire 0 对应 limb 0 的 bit 0，与 PennyLane 的态矢量 basis index 端序不直接等同。序列化时按 wire 标签映射，不按整型态矢量索引直接拷贝。

`P(x,z)=i^{popcount(x&z)} X^x Z^z`，其中 popcount 跨全部 limbs。I=(0,0), X=(1,0), Y=(1,1), Z=(0,1)。

对两个词 p,q，乘积词为 `(xp xor xq, zp xor zq)`；相位指数（mod 4）为 `k(p)+k(q)-k(p xor q)+2 popcount(zp&xq)`。`k(p)=popcount(xp&zp)`。`phase= i^exponent`。对易奇偶为 `popcount((xp&zq) xor (zp&xq)) mod 2`（跨 limbs 累加奇偶）。weight=`popcount(x|z)`。最后一个 limb 未使用位必须为 0。

Hermitian observables 采用实系数；代数乘法的相位单独表示。初始化及所有 kernel 拒绝 NaN/Inf。v0.1 只承诺 FP64；浮点舍入不可避免，exact 表示无有损算法截断，不代表无限精度。

### 4.3 初态 overlap

对计算基态 `|b⟩`，若 P 含 X 或 Y（即 x 非零），overlap=0，否则为 `(-1)^popcount(z&b)`。不需要显式构造包含 2^n 个 Z 词的密集初态向量。全零态是 b=0 的特例。

### M11.5 乘积态与共享前向

仅当电路可合法拆成 `U(x,θ) = Uθ Uenc(x)`（右侧先作用），且输入前缀产生无纠缠乘积态时，才可移除该前缀的传播任务。

令 `ρ_b = ⊗ᵢ ρ_{b,i}`，每个局部态由 Bloch 分量 `(rX,rY,rZ)` 表示。对 Pauli Word `P`：

```text
φ_b(P) = Tr(ρ_b P) = ∏ᵢ r_{b,i,Pᵢ},  r_{b,i,I}=1
```

对于 `RY(x)|0>`，局部分量为 `(sin x, 0, cos x)`；先 H 后 RY(x) 为 `(cos x, 0, -sin x)`。必须按真实门序计算，不能用交换门序或等价合并假设代替验证。优先支持输入端 H/RY 组合；其他单线准备门是否支持由 ADR 明确。

内部可采用 `ProductState` 或等价的局部特征表示，扩展现有 basis overlap。若提供外部 Bloch 输入，必须校验 shape、有限实数、wire 对齐及物理合法性（Bloch 范数 ≤1，允许明确的 FP64 容差）；若仅支持纯乘积态，则明确范数条件。保留固定/动态 wire、BasisState 及跨 limb 语义。

移除编码门仅对 Exact 数学等价；LocalTruncated 中门日程改变可能导致不同 mask，故第一版显式拒绝有损配置（包括非空 weight 上限）以及 Rewind。

**共享前向**

对共享线路（含允许的固定噪声时使用相应 Heisenberg 对偶）及每个 native observable `O_m`：

```text
Eθ†(O_m) = Σ_P c[m,P](θ) P
f[b,m]   = Σ_P c[m,P](θ) φ_b(P)
```

只传播共享线路一次/observable，再分块或流式收缩全部样本的 overlap。不得默认物化 B×S 的完整特征矩阵；B=32、S=667,888 时，仅 FP64 特征矩阵就约 163.1 MiB。必须限制临时缓冲并记录开销。

### M12 局部导数

| Pauli 因子 | RY(x) | 导数 | H 后 RY(x) | 导数 |
|---|---|---|---|---|
| I | 1 | 0 | 1 | 0 |
| X | sin(x) | cos(x) | cos(x) | -sin(x) |
| Y | 0 | 0 | 0 | 0 |
| Z | cos(x) | -sin(x) | -sin(x) | -cos(x) |

不得将 H 后 RY 与 RY 后 H 混淆，不改变已有 `hadamard=True` 的含义。通用 H/RY 前缀及多个角对应一个 wire 的可训练解析不是本次显式共享接口的必做范围。

## 5. 核心数据类型与 API 契约

以下是语义接口草案，命名及模板细节可在 M1 评审时调整，但行为契约保持。

```cpp
namespace pauliprop {
using Wire = std::uint32_t;
using ParamSlot = std::uint32_t;
using Scalar = double;

enum class Phase : std::uint8_t { Plus=0, PlusI=1, Minus=2, MinusI=3 };
template<std::size_t Limbs> struct PauliWord {
    std::array<std::uint64_t, Limbs> x{}, z{};
    bool operator==(const PauliWord&) const = default;
};
template<class Word> struct Product { Word word; Phase phase; };
template<class Word> Product<Word> multiply(const Word&, const Word&);
template<class Word> bool commutes(const Word&, const Word&) noexcept;
template<class Word> std::uint32_t weight(const Word&) noexcept;

template<class Word> struct Term { Word word; Scalar coeff; };
enum class Storage { Hash, SortedVector, Auto };
enum class GradientEngine { Auto, Forward, CachedReverse, Rewind };
enum class GradientSemantics { Exact, LocalTruncated, ApproximateRewind };
struct Truncation {
    double min_abs_coeff = 0.0;
    std::optional<std::uint32_t> max_weight;
};
struct ResourceLimits {
    std::optional<std::size_t> max_terms;
    std::optional<std::size_t> max_input_contributions;
    std::optional<std::size_t> max_workspace_bytes; // native live scratch bytes per tape
};
struct Options {
    Storage storage = Storage::Auto;
    GradientEngine gradient_engine = GradientEngine::Auto;
    GradientSemantics gradient_semantics = GradientSemantics::Exact;
    Truncation truncation{};
    ResourceLimits limits{};
    unsigned threads = 1;
    bool deterministic = true;
};
}
```

### 5.1 宽度选择

编译期特化 `Limbs=1,2,4,8`，对应最多 64/128/256/512 wires。P0 验收 1…512 wires 的编码及小规模支持集传播（不是保证任意 512-qubit 电路可运行）。大于 512 时显式报 unsupported；动态宽度后续实现。比较器按固定 limb 顺序对 x,z 建立严格全序；hash 对全部有效 limbs 计算。XOR 不必保持全局有序，因此不得假设分支序列总是已经排好序。

### 5.2 PauliSum 容器

| 操作 | 契约 |
|---|---|
| `add(word, coeff)` | 贡献累加，允许构建期存在重复词；拒绝非有限输入及累加溢出，失败保持原值 |
| `canonicalize()` | 归并重复词、移除精确零；Sorted 稳定排序/唯一化并复用存储 |
| `find(word)` | 缺失时数学系数为零；不可隐式插入；已绑定容器拒绝不同 wire 数 |
| `erase_if(predicate)` | 先归并和移除精确零，再对唯一项调用 predicate；仅在指定阶段截断 |
| `for_each_term(visitor)` | 只读唯一非零项；Hash 顺序未指定，Sorted 规范化后有序且无复制；dirty Sorted 可分配 snapshot |
| `snapshot_terms()` | 显式分配、拥有内容的有序快照 |
| `size()/storage_size()` | size 为逻辑唯一非零项数，规范化前后相同；storage_size 为后端物理记录数 |
| `clear()/reserve()` | 容量复用；clear 重置维度及旧数据，reserve 不改变逻辑内容 |

首次成功 add（包括零系数）绑定 num_wires，后续 add/find 必须保持一致；全相消或截断为空仍保留维度，只有 clear 解除绑定。Hash 和 Sorted 按每个词的贡献插入顺序进行 FP64 累加，拒绝中间溢出；不同重排不承诺 bitwise 相同。visitor 接收 `const Word&` 与系数值；引用仅在当前回调期间有效，不得保存，回调不得修改容器。dirty Sorted 的 size/find/add 可为线性或排序复杂度；优化前以正确性为准，不能据此宣称性能达标。

HashPauliSum 可使用 `std::unordered_map` 作为首版基准。SortedPauliSum 初版采用 `std::vector<Term>` + stable sort/reduce；P0 后期优化为分支归并，须先证明 ordering invariant。Zero-primal 词可以在仅 forward 的精确运行中删除，但梯度引擎必须保留必要结构或单独的 derivative support，不能根据当前非零系数推断可微结构。存储与结构 support 分离。

### 5.3 Circuit IR

```cpp
// 逻辑结构示意：具体用 variant 或紧凑 SoA 由 benchmark 决定。
struct CliffordOp { CliffordKind kind; std::vector<Wire> wires; };
struct RotationOp { EncodedPauli generator; double angle;
                    std::optional<ParamSlot> trainable_slot; };
using Operation = std::variant<CliffordOp, RotationOp>;
struct Circuit {
    std::uint32_t num_wires;
    BasisBits initial_bits;
    std::vector<Operation> gates;           // 物理执行顺序
    std::vector<Observable> observables;    // tape 测量顺序
    std::size_t num_trainable;
};
```

ParamSlot 只表示预处理后 tape 的可训练标量槽位。Python 在分解后根据 `trainable_params`/parameter metadata 重新生成槽映射。相同用户变量重复出现由 PennyLane 经典 Jacobian 回传；不得在 C++ 中把数值恰好相等的门参数合并。C++ 对同一显式 slot 可累加贡献（若 IR 合法使用共享 slot）。不可训练旋转仍然参与 propagation。若分解出现 trainable observable 或非标量门参数，应拒绝或先由 PennyLane 正确变换为支持类型。

## 6. 传播引擎设计

### 6.1 标准算法

```text
propagate(circuit, observable, options):
    a = canonicalize(observable)
    for gate in reverse(circuit.gates):
        check resource budget before expanding
        candidates = apply(gate, a, reusable_workspace)
        b = canonicalize(candidates)        # merge first
        a, discarded = truncate(b, options.truncation)
        update diagnostics(discarded, counts)
    return overlap(a, circuit.initial_bits), a, diagnostics
```

PauliRotation 分支最多产生两项；Clifford 为带符号的置换，一项进一项出。rotation kernel 预计算 sin/cos；Clifford 使用小型局部 lookup table 作为正确性参考，再换成 bitwise kernel。CNOT/CY/CZ/SWAP 必须测试所有两 wire Pauli 组合（16 种）。GlobalPhase 与 Identity 不触发传播或截断；零角度及全 I 生成元的 PauliRotation 仍占一个序列化门步骤，执行 merge/truncate。近似结果因此依赖门的序列化日程；零角度可训练门在 M4 微分 IR 中不得删除。

### 6.2 门支持表

| 原生 | 经 PennyLane 分解 | 后续范围或显式拒绝 |
|---|---|---|
| X,Y,Z,H,S,S†,CNOT,CY,CZ,SWAP | Rot,U1/U2/U3,PhaseShift | 任意 QubitUnitary（FR-13d） |
| RX,RY,RZ,PauliRot,MultiRZ,IsingXX/YY/ZZ | CRX/CRY/CRZ、Toffoli、CSWAP（支持分解时） | 任意不可合法分解门 |
| Identity,GlobalPhase,T,T†,SX,SX†（固定角/Clifford） | Adjoint、Controlled 的受支持分解 | Reset、MCM 显式拒绝 |
| 固定概率 DepolarizingChannel、AmplitudeDamping（M7） | — | 其他固定通道见 §13.2 |
| 固定概率 BitFlip、PhaseFlip（M9a） | — | 白名单以外的通道显式拒绝 |
| 固定概率 PhaseDamping（M9b） | — | 白名单以外的通道显式拒绝 |
| 固定概率 CorrelatedXXFlip（M11） | — | 通用双线 Kraus/PTM 显式拒绝 |

固定概率通道采用对应 Kraus 算子的 Heisenberg 对偶映射，只作用于目标 wire
的局部 Pauli 因子。所有支持的通道均保持 I。退极化对 X/Y/Z 乘以 `1 - 4p/3`。
振幅阻尼对 X/Y 乘以 `sqrt(1 - p)`，将 Z 映射为 `(1 - p)Z + pI`。
BitFlip 保持 X，将 Y/Z 乘以 `1 - 2p`。PhaseFlip 保持 Z，将 X/Y 乘以
`1 - 2p`。PhaseDamping 保持 Z，将 X/Y 乘以 `sqrt(1 - p)`。
详见 [M9 噪声 ADR](adr/2026-12-11_m9-single-wire-noise.md)。
双线 CorrelatedXXFlip 保持 Pauli 词，恰有一条 wire 的因子为 Y/Z 时
系数乘以 `1 - 2p`。每个词至多产生一个非零候选。
见 [M11 ADR](adr/2026-12-12_m11-correlated-xx-noise.md)。
概率必须为 [0, 1] 内的有限实标量，通道概率不广播；每个通道占一个 Apply → Merge →
Truncate 步骤，含概率为零的通道。零系数分支不计入候选，恒等分支保留
其他 wire 的因子。Hash 和 Sorted 均在候选分配前执行 `max_terms` 检查。
设计取舍见 [M7 噪声 ADR](adr/2026-12-08_m7-single-wire-noise.md)。

只接受分解后的原生集合，递归深度及门数应受限；分解必须保留参数链式关系。若上游门无法分解到该集合，预处理拒绝。物理初态仅允许开头单个 BasisState（允许作用于子集，其他 wires 为零），不允许中途初始化。

### 6.3 截断及资源语义

每个门之后，先 merge 再截断。P0 按 `abs(c)<epsilon` 且 epsilon>0 删除，weight 超过 max_weight 删除。恰好等于阈值保留；weight 等于上限保留。阈值为 0、max_weight=None 即无损模式。初始 observable 不主动截断（零门电路需得到原期望值）；该决策若与 Julia 某些路径不同，基准须注明。

M2 的 `max_terms` 限制初始 canonical 非零词数及每门非零 pre-merge 候选数；初始重复贡献可在归并前超过此数，并不受物理分配上限保护。`max_input_contributions` 单独限制原始 observable 贡献数，含重复及相消项；零值禁止任何原始贡献。传播在构建初始 sum 前检查贡献数和字节乘法溢出，门展开在候选分配前检查 `max_terms`。M5 的 `max_workspace_bytes` 按 tape 限制原生工作区的实时分配字节，包括解析后的 observable、当前项、快照、候选、排序、梯度缓存和线程工作缓冲。预算前置于原生分配，超限显式报错。top-K 为 P1，有明确 tie-breaker 才能引入。

误差诊断：每步去掉的系数向量 d_t，在酉传播下 `|f-f̃| ≤ Σ_t ||d_t||_1`（使用 Pauli 算符范数为 1 和酉共轭保持范数；不含浮点误差）。记录 `discarded_l1`、`discarded_l2_squared`（统计而非普适误差界）、`peak_terms`、`generated_terms`、`merged_terms`、`discarded_terms`。该界只针对期望值，不提供梯度误差保证。不要为获得看似物理的输出而 clamp expectation 到 [-1,1]；近似可能违反原算符谱界，应如实返回并提供诊断。

## 7. 微分引擎：一阶导数契约

### 7.1 区分三个数学目标

| 语义 | 被微分的对象 | 实现与约束 |
|---|---|---|
| Exact | 无损电路期望值 f | 无损传播；Forward AD/Cached Reverse；Rewind 只有通过独立精确性门槛才可宣称 exact |
| LocalTruncated | 当前截断程序 f̃ 的固定选择结构分支 | 保存 mask；在截断边界之外使用链式法则；不对 mask 决策求导 |
| ApproximateRewind | 采用支持集限制和逆向重建的估计梯度 | 显式 opt-in，可能不同于 f 或 f̃ 的梯度；无噪声 |

硬阈值在边界可能不连续，不存在经典导数。`LocalTruncated` 在临界处只返回所选分支的导数，记录 `near_truncation_boundary` 诊断（默认 `abs(|c|-epsilon) <= 64*eps_machine*max(1,|c|,epsilon)`；这不是数学上的可微性证明）。精确零系数的结构性词在 epsilon=0 时不能被视为有损 mask。

Parameter shift 及 finite diff 由 PennyLane 实现。无损模式两者都支持；有损模式默认拒绝 parameter-shift，以免将非线性截断程序误认为标准量子门的移位公式。允许用户显式使用 finite-diff 估计 f̃，但需注明步长与跨界敏感性；它不属于原生 device derivative。若将来支持截断下 parameter shift，应作为独立的估计器 opt-in，不标为 exact。

### 7.2 Forward AD / JVP（独立正确性参考）

给 tape 参数方向 `v ∈ R^p`，`a0` 为固定 observable，`ȧ0=0`。设 `at = Dt Mt a_(t-1)`，Dt 是本次 forward 的保留 mask（exact 时为恒等）。

```text
for t = 1..L:
    b = M_t a
    db = M_t da + v[slot_t] M'_t a   # fixed gate 的局部项为零
    mask = select_after_merge(b)
    a  = mask(b)
    da = mask(db)
return overlap(a), overlap(da)
```

`M'_t P = -sinθ P + i cosθ GP`（反对易时）；对易时为 0。mask 在无损模式不限制到 b 的数值非零项；必须保留 db 中可能出现的独立词。近似模式 epsilon>0 时真实选择依据 primal 而非 tangent；若仅 max_weight，mask 由词的 weight 决定，对结构性的零系数也适用。直接 JVP 只需一个 tangent sum；完整 Jacobian 的参考实现可按 basis vector 重复调用，不用于性能主路径。

### 7.3 Cached Reverse AD（v0.1 原生精确/局部梯度默认引擎）

核心设计：不能把 λ 初始化为仅含最终数值非零词，也不能简单过滤到当前非零词。否则 θ=0 的旋转梯度会丢失。需使用结构 support S_t：从 observable 初始 support 出发，每步生成所有可能的出词（对反对易旋转包括 cos 与 sin 分支，即使当时系数为 0），在真正的截断 mask 上过滤。无损时保留所有结构性出词。固定角门可以安全保留较大结构 support，避免特值引入错误。

```text
forward trace:
    a0, S0 = canonical observable
    for t=1..L:
        raw, structural_targets = apply_with_structure(M_t, a, S)
        mask = select(raw, structural_targets, truncation)
        save(a, S, mask, gate)     # 每步保存 pre-gate primal/support
        a = mask(merge(raw))
        S = mask(structural_targets)
    f = overlap(a)
    lambda = {P: overlap(P) for P in S_L}   # 仅结构可达词，不枚举 2^n

backward:
    for t=L..1:
        a_prev, S_prev, mask, gate = trace[t]
        mu = mask_transpose(lambda)        # mask 是对角选择算子
        if gate has trainable slot:
            g[slot] += dot(mu, M'_t a_prev)
        lambda_prev[P] = sum_Q M_t[Q,P] * mu[Q] for P in S_prev
        lambda = lambda_prev
    return f, g
```

该算法计算固定选择结构下的精确链式法则（exact 无损或 local 截断）。逆向步骤通过每个输入 Pauli 词的至多两个输出 partner 直接 gather，不必构造完整转移矩阵。对零系数但梯度需要的结构词，λ 仍可非零。Cached Reverse 内存为 O(Σ|S_t| + Σ|a_t|)，不是 O(L) 标量；须受预算限制。P1 可按块 checkpoint/recompute，但重放必须使用相同 mask 或相同确定性规则。无需假设 M 可逆，因此后续可支持噪声 PTM。

### 7.4 Rewind Gradient（显式 opt-in 性能路径）

对酉门且无截断，`M_t^-1=M_t^T`，从 a_t 可以重建 a_(t-1)。若存在截断，逆向重建的算符不再等于原中间量。参考 Julia rewindgradient 的两遍传播方法 [S4,S5]；本设计将支持集限制与逆向截断视为显式近似。

```text
A = propagate(O)       # Heisenberg 顺序，使用 configured truncation
f = overlap(A)
Lambda = overlap seeds restricted to selected support
for t=L..1:
    g[slot] += dot(Lambda, M'_t M_t^T A)   # 等价生成元对易子公式
    A_reconstructed = apply(M_t^T, A)
    A = merge_and_truncate(A_reconstructed)
    Lambda = apply(M_t^T, Lambda)
    Lambda = restrict_to_defined_rewind_support(Lambda, A)
return f, g, diagnostics
```

M4 的 Rewind 在最终算符 support 上初始化 dual，按逆门传播，再与同一步重建算符的保留 support 取交集。零系数阈值保留结构零词，正阈值按重建后的系数与权重筛选。数值对照与调度差异见 [M4 微分 ADR](adr/2026-12-05_m4-native-gradients.md)。可用 `M'_t M_t^T` 的生成元作用直接计算内积，不显式构造导数算符；Hash backend 查表，Sorted backend 首版二分，后续 galloping/分段归并。梯度记录使用物理 gate slot 而非循环索引。

**精确性门槛：** 零系数、相消、特殊角及结构性 support 若未通过数学审查和 T21–T28，不得将 Rewind 声明为 Exact；M4 仅将 Rewind 暴露为 ApproximateRewind。若显式要求 `gradient_engine=rewind` 且 `gradient_semantics=exact`，应报不支持，而不是静默返回估计梯度。auto 在 Exact/LocalTruncated 选择 Cached Reverse；只有显式选择 ApproximateRewind 才执行 Rewind。梯度预算不足时报资源异常。Rewind 不支持 noise/reset。两遍 gate applications 是算法层面描述，实际项增长和峰值内存不保证只有一次传播的两倍。

### 7.5 Jacobian、VJP、JVP

单 tape k 个测量、p 个可训练标量，C++ 统一 `values[k]`，`jacobian[k,p]`，`jvp[k]`，`vjp[p]`。计算 `Jᵀv` 的最保守实现是分别计算各测量梯度并加权累积（不物化完整 J）；在 Exact 模式，可将 observable 合并成 `Σv_i O_i` 计算一次 VJP。LocalTruncated/ApproximateRewind 禁止默认执行此合并，因为截断路径不保证线性。零参数/零 cotangent 必须返回形状正确的空/零结果。`execute_and_compute_*` 复用同次 forward 的 trace、结果和统计；不能重复执行后悄悄返回不同截断结构。

### 7.6 Exact Shared Batch VJP

实验入口只接受全零权重或非零 cotangent 绝对值跨度不超过 2^40 的请求。
超界须在传播前拒绝。共享权重路径从局部乘积、跨样本求和到反向及 checkpoint
重放均保留分离指数的 dual。乘上物理槽位导数后才将每项贡献舍入为 FP64，
可表示的次正规数必须保留。不可表示的小贡献允许按 FP64 舍入到零，禁止 epsilon
截断。溢出和非有限结果仍报错。严重相消不保证相对误差，不隐式回退。
详见[共享梯度下溢决策](adr/2026-12-14_shared-vjp-underflow.md)。

令 `w[b,m] = ∂L/∂f[b,m]`，共享参数梯度为：

```text
λ[m,P] = Σ_b w[b,m] φ_b(P)
∂L/∂θ_j = Σ_m Σ_P λ[m,P] ∂c[m,P]/∂θ_j
```

在 Cached Reverse 的终端 structural support 上初始化 `λ`，而非仅对非零 primal 项初始化。这样即使 primal 为零，结构支撑上的非零导数仍能贡献梯度。反向使用现有 dual gather、物理参数槽位和 checkpoint/recompute，不另建数学引擎。

每个 observable 的样本累加顺序固定；测量之间仍按既有顺序归约。不同线程配置不得改变同一新路径的结果或异常顺序（沿用现行确定性契约）。新旧路径改变了浮点运算顺序，采用预先登记的容差比较，而非强制逐字节相同。

### 7.7 Exact Input 与 Joint VJP

```text
dx[b,j] = Σ_m Σ_Q g[b,m] c[m,Q] f'[Q_j](x[b,j]) ∏_{i≠j} f[Q_i](x[b,i])
```

`dx` shape `[B,N]`，不同样本的输入梯度保持独立；不能沿 batch 求和或将 cotangent 隐式平均。输入 VJP 只需最终 canonical 非零 primal 项。若某项的系数恰为零，则其输入导数贡献为零；但若 `φ_b(Q)=0`，不能据此删除该项的输入导数。局部特征为零时可能有非零导数。

每个 observable 在一次 joint VJP 中只构造一次共享初始传播/trace。终端 final primal 可用于 input contraction，终端 structural support 用于 weight dual，然后沿用原有 Cached Reverse / checkpoint replay。输入 VJP 不需要对 suffix 反传；input-only 路径不得为了实现方便构造完整梯度 trace/support。weight-only 路径不得分配不必要的 `[B,N]` 输入梯度缓冲。

M 个 expectation：一次 forward 计 M 次 initial sweep；一次 joint backward 计 M 次 initial sweep（加上独立统计的实际 replay），而非 M×B 或 2M。分开 forward/backward 可以各建一次，不要求跨调用缓存。第一版同样不要求跨不同 observable 共享传播。零 cotangent 的任务策略维持旧约定，避免因快捷路径改变验证、异常或统计语义；若要引入跳过，另行明确契约。

#### 前缀积/后缀积与零因子

```text
L[0] = 1; L[i+1] = L[i] f_i
R[N] = 1; R[i] = f_i R[i+1]
∂φ/∂x_j = L[j] f'_j R[j+1]
```

一次前缀扫描、一次后缀扫描，或数学等价的稀疏扫描。禁止无保护使用 `φ/f_j`，尤其禁止根据 overlap 为零提前返回整个输入导数。一个零因子时只可能在其位置产生非零导数；两个或更多严格零因子时全部一阶偏导为零。Y 因子与其导数均为零，可以据此安全跳过整个输入导数。不要将很小的非零因子当作严格零，也不能通过人为阈值删除 Exact 梯度。

最低解析例：RY 编码 `expval(X0 @ Z1)`，x=(0,0)，y=0，dx=(1,0)；`X0 @ X1` 在 x=(0,0) 时 dx=(0,0)；`X0 @ Z1` 在 H 后 RY 编码 x=(0,0) 时 dx=(0,-1)。I 的输入导数恒零；Y 及含 Y 的词对实编码的一阶输入导数恒零。

按非 I 因子稀疏扫描，最坏时间 O(B N Σ K_m)，K_m 为每个测量的终端非零词数。

权重梯度按 §7.6 在结构支撑上初始化，输入梯度只收缩终端 primal。沿用非零权重跨度限制。dx 以分离指数计算前后缀积，每词每线的最终贡献按 §7.6 舍入，溢出仍报错。

### M13 共享训练上下文的梯度不变量

仅限 FP64 Exact、乘积态输入和 Cached Reverse。FR-16 的数学定义、缩放乘积、
零因子、动态范围和病态相消约束不变。复用仅改变存储与重算时机。每个原生
expectation 独立建立 ReverseState，保存 terminal primal、完整结构支持及必要的
trace 或 checkpoint。dx 只收缩 primal，dw 在反向收到 cotangent 后对完整支持
初始化 dual，保留零系数可导项。仅保存非零终端项不能替代权重路径。

M 个测量默认前向、联合反向各执行 M 次初始传播。显式训练上下文在前向完成 M 次
初始传播及建轨，消费时独立初始传播为 0。完整 trace 无重放，checkpoint 按有效门
实际重放，保留原门索引、no-op、零角和零概率语义。禁止跨测量合并、提前构造
加权 dual 或跳过零 cotangent 的验证与计数。按既有样本、测量顺序确定性归约。

## 8. PennyLane Device 适配层

### 8.1 Python 公共 API

M4 的一阶梯度用法：

```python
import pennylane as qml

dev = qml.device(
    "pauliprop.cpu", wires=2, shots=None,
    min_abs_coeff=0.0, max_weight=None,
    max_terms=None, max_input_contributions=None,
)

@qml.qnode(dev, diff_method="device")
def circuit(theta):
    qml.RY(theta, wires=0)
    qml.CNOT(wires=[0, 1])
    return qml.expval(qml.Z(1))
```

无损模式下 `diff_method="best"` 默认使用原生设备梯度。截断下使用 `diff_method="device"` 时，必须显式设置 `gradient_semantics="local_truncated"` 或 `"approximate_rewind"`。纯前向可设置 `diff_method=None`；有损有限差分须设置 `allow_approximate_finite_diff=True`。

`gradient_engine` 接受 `"auto"`、`"cached_reverse"`、`"rewind"`，引擎和语义不兼容时构造失败。JVP 固定走 Forward AD。 `max_gradient_terms` 默认 1,000,000，限制 Cached Reverse 保存的 primal/结构词条和当前结构 support、Forward AD 每步归并容器的不同 tangent 键（包括尚未清理的相消零键），以及 Rewind 每步结构 support。传入零 cotangent 时，VJP 仍按同样的每测量预算执行。设备资源由构造参数设置，非空 `ExecutionConfig.device_options` 将被拒绝。它按词条计数。`max_workspace_bytes` 独立限制原生工作分配，两种上限同时生效。 `max_weight`、`max_terms`、`max_input_contributions` 继续转发至传播核心。

Cached Reverse 默认使用 full trace。可设置正整数 `checkpoint_interval`
按实际传播门数分段，适用于 Exact 和 LocalTruncated 的 Jacobian 与 VJP。
JVP 使用 Forward AD。Approximate Rewind 与该参数互斥。重放的非 no-op
门数按 tape 汇总为 Tracker 的 `recomputed_steps`，传播统计取原始 sweep。
参数默认值为 `None`。parameter-shift 和有限差分执行前向传播。
`recomputed_steps` 按 native observable 求和，例如双线概率展开为三个
非恒等 Z moments。单段或间隔为 1 时，峰值 PMR 可能等于或高于 full trace。
多个独立预算同时超限时，错误消息的优先级不属于公共契约。
见 §13.3。

设备接受固定 wires 或从 tape 推导动态 wires，统一映射为内部连续索引，并在传播前检查原始 tape 所有 wires；拒绝超过 512 wires。只接受开头单个 BasisState，测量支持 Pauli observable 的解析期望值及 §8.4 的计算基概率和 Pauli 和方差。可训练 observable 系数在梯度展开前拒绝；固定实系数允许。未知操作/测量、有限 shots、不受支持的通道与中途测量显式拒绝。

### 8.2 Device 方法

以 0.45.1 现代 Device 为基线，选择 `setup_execution_config` 与 `preprocess_transforms` 路径，由基类组织 preprocess；不同时重写存在互斥关系的旧式路径 [S6,S8]。

```python
class PauliPropagationDevice(Device):
    name = 'pauliprop.cpu'
    def __init__(self, wires=None, shots=None, **options): ...
    def setup_execution_config(self, config=None, circuit=None): ...
    def preprocess_transforms(self, execution_config=None): ...
    def execute(self, circuits, execution_config=None): ...
    def supports_derivatives(self, execution_config=None, circuit=None): ...
    def compute_derivatives(self, circuits, execution_config=None): ...
    def execute_and_compute_derivatives(self, circuits, execution_config=None): ...
    def supports_vjp(self, execution_config=None, circuit=None): ...
    def compute_vjp(self, circuits, cotangents, execution_config=None): ...
    def execute_and_compute_vjp(self, circuits, cotangents, execution_config=None): ...
    def supports_jvp(self, execution_config=None, circuit=None): ...
    def compute_jvp(self, circuits, tangents, execution_config=None): ...
    def execute_and_compute_jvp(self, circuits, tangents, execution_config=None): ...
```

`ExecutionConfig` 应用不可变更新；明确 `gradient_method`, `use_device_gradient`, `use_device_jacobian_product`, `grad_on_execution` 和 `derivative_order` 的兼容组合。仅对真实支持的原生 `device` 一阶导数返回 True；`best` 由 config 解析成支持的 device 路径；parameter-shift/finite-diff 留给 PennyLane gradient transforms，不返回 native True。对 unsupported `backprop/adjoint`（名称不等于本项目 Rewind）、higher-order、shots 或不可分解 tape 返回 False 或在配置时明确失败。对 approximate_rewind，JVP 不等于该估计 Jacobian 的乘积，首版 `supports_jvp=False`；若用户显式请求不支持的 JVP，拒绝，不能替换成另一数学目标。原生设备 VJP 和 Jacobian 的语义须一致。

### 8.2.1 M4 梯度能力与近似日程

支持 PennyLane `>=0.45.1,<0.46`。原生 API 提供 Jacobian、JVP 与 VJP 及相应的联合执行接口。

| 执行模式 | 梯度 |
|---|---|
| 无损，默认 Exact | `best`、`device` 使用原生一阶梯度；可显式选 parameter-shift、finite-diff |
| LocalTruncated | 显式 `device`，使用每项测量各自前向的固定 mask |
| ApproximateRewind | 显式选择该语义，支持原生 Jacobian 与 VJP；查询 JVP 返回 False |
| 有损有限差分 | 显式 `finite-diff` 且设置 `allow_approximate_finite_diff=True` |

有损传播拒绝 `best` 和 parameter-shift。 JAX 显式请求 `device_vjp=True` 时，PennyLane 的设备乘积路径也需要原生 JVP，因此 Rewind 会拒绝此组合。`device_vjp=False` 时，JAX 可对返回的估计 Jacobian 做框架内乘积。Autograd 和 Torch 的反向路径可继续使用 Rewind 原生 VJP。近似梯度沿 M3 确立的有序序列化门日程执行；保留可训练零角度 rotation。导数接口在 tracker 中记录每个测量的前向 `near_truncation_boundary`。`rewind_stats` 描述逆向重建算符的传播和截断。联合执行还记录前向 `pauli_stats`、`executions` 和 `native_propagations`。单独求导内部执行的 primal sweep 计入导数调用，执行计数仅记录对外执行。批次异常保留已完成 tape 的 tracker 记录，调用不返回部分结果。

原生路径在广播展开前保留参数类型并完成受限分解，在数值序列化时校验旋转及 GlobalPhase 的有限标量参数，并交由 PennyLane 计算经典链式关系。显式 parameter-shift 下广播参数梯度仍受 PennyLane 0.45.1 的 transform 限制。手动使用低层 Device 导数时，参数坐标为预处理后的 tape slots。含支持通道的电路可对旋转参数使用 Exact 或 LocalTruncated 的 Jacobian、JVP 与 VJP。梯度沿同一稀疏线性映射传播，Cached Reverse 通过该映射取转置作用。训练态制备、observable 系数、噪声概率、二阶梯度与含通道的 Rewind 显式拒绝。

### 8.3 Preprocessing pipeline

```text
validate_shots / mcm / wires
 -> validate_state_preparation
 -> decompose_to_supported_gates (gradient-aware, preserve chain rule)
 -> broadcast_expand if needed
 -> validate_measurements_and_observables
 -> validate_trainable_parameters / gradient config
 -> serialize each resulting tape
```

实际 transform 顺序及签名以固定 PennyLane 版本测试为准。遵守 transform 契约：返回 tape batch 和 postprocessing callable，后者还原广播及原始测量结构；不得 detach 用户参数而破坏 classical Jacobian。Python/C++ 边界只转换已经由 PennyLane 管理的数值 tape，不试图让 nanobind 内部参与框架 tracing。

Observable 使用 PennyLane Pauli representation，允许实系数 PauliWord、Sum、Prod、SProd、Hamiltonian；拒绝 `pauli_rep=None` 或无法安全转换的 observable，拒绝可训练系数。Hadamard 若能转换为固定实系数 X/Z 组合可支持。每个测量的 PauliSum 先 canonicalize 再传播。近似模式不自动将多个测量合并或先拆 Hamiltonian 再分别传播；两者会改变截断程序。

PennyLane 0.45.1 的 `qml.execute` 配置钩子只收到批次首个 tape。
原生梯度在 lowering 前校验每条原始 tape。parameter-shift 和 finite-diff 在各自的
外层梯度展开前校验每条原始 tape，保留 PennyLane 自身的展开与梯度规则。
直接调用 `Device.execute` 只计算前向值，接受已数值化的 tape，不按原始
可训练槽位解释梯度配置。手动运行 PennyLane 梯度 transform 的调用方须先对
每条原始 tape 调用 `setup_execution_config(config, tape)` 并明确 `trainable_params`。
有限差分仅支持 `n=1`，允许更高精度的 `approx_order`；有损 opt-in 必须为布尔值。

PauliRot、MultiRZ 和 IsingXX/YY/ZZ 各映射为一个原生传播步骤。U1/U2/U3 使用受限分解。Python 的 `max_input_contributions` 逐测量限制 PennyLane 已生成的 PauliSentence 条目数，不约束源表达式构造或总内存；超限抛 `pennylane_pauliprop.ResourceLimitError`。普通 observable 由原生 `make_terms` 检查并带完整位置/峰值字段；方差原始 PauliSentence 的预检同样使用该类型并记录 `contributions`、`limit`、`measurement_index`、`tape_index`、`peak_workspace_bytes=unavailable`。该 Python 预检尚未进入原生传播或分配工作区；`measurement_index` 取该方差将展开的首个原生 observable 位置，`tape_index` 为批次内序号。Tracker 的 `executions` 和 `simulations` 均以 tape 计数；`native_propagations` 以测量计数，`native_gate_count` 为每次 tape 序列化的门数，`resources` 描述进入设备的逻辑 tape。

T71 条件立项，通过资格、shape 和成本验证前保留 broadcast_expand。不得从参数值相等推断共享。

### 8.4 输入输出形状（analytic、已展开 tape）

M8 支持 `qml.probs(wires=...)` 的无损前向计算，单个测量覆盖 1–8 个
wire，电路仍可使用最多 512 个 wire。空 wire 列表测量固定设备的全部 wire，
动态设备则使用 tape 的 wire 顺序；显式请求按给定顺序排列，首个 wire
是结果索引的最高位。每个非空子集的 Z 串期望独立传播，空集的期望为 1。
对期望向量执行逆 Walsh–Hadamard 变换得到计算基概率。运算为 FP64，
保留浮点舍入误差，不做截断、clamp 或重新归一化。旋转参数的一阶梯度
支持原生 Jacobian、JVP、VJP 及 PennyLane parameter-shift/finite-diff；
恒等矩的导数为零，VJP 使用概率变换的转置映射。Rewind 概率梯度、
有限 shots、旋转基概率及有损概率配置显式拒绝。无损前向可使用配置了 Rewind
的设备。Tracker 的 `results` 返回逻辑测量结果，`native_propagations`
和 `pauli_stats` 在前向及联合求导时按实际传播的词计量。单独求导时记录
梯度调用次数及诊断。

无损前向的 `qml.var` 支持至多 16 项的固定实系数 Pauli 和。移除恒等项
后，传播归一系数的单词及对易积词，重复词只传播一次。由 FP64 矩计算
协方差，在有理数中积累系数加权结果并统一舍入到 FP64。确定性 Pauli 的
协方差为零，反对易项的对称积为零。原始 Pauli 和及每个实际传播遵循输入项
检查，`max_terms` 按每个矩执行，所有矩共享 tape 工作区。超出有限 FP64
范围报错，下溢按 FP64 舍入。基础传播精度仍为 FP64。方差走
`diff_method=None`；拒绝有损方差、可训练 observable 和方差梯度。

| 方法 | 单 tape 内结果 | batch 结果 |
|---|---|---|
| execute | k=1: scalar 或概率向量；k>1: tuple，元素保持测量顺序 | 外层 tuple，顺序与 tape 相同 |
| compute_derivatives | 每项测量按参数组织结果。单参数返回标量或概率向量，多参数返回 tuple；多测量再加测量层 | 外层 tuple |
| compute_jvp | 每项测量返回标量或概率向量；多测量返回 tuple[k] | 外层 tuple |
| compute_vjp | shape (p,) 的数组 | 外层 tuple |
| execute_and_compute_* | `(results_batch, derivatives_batch)` | 保持上述各自结构 |

空参数、空 batch、single circuit vs sequence 的特殊返回契约以 0.45.1 官方 Device 及实际 `qml.execute` 集成测试为准；实现统一内部 batch，入口适配所支持的调用形式。不能以裸 `(batch,k,p)` ndarray 代替 PennyLane 嵌套结构。广播在 transform 后由 postprocessor 还原。若实际版本存在差异，以兼容测试为准并更新本文。

### 8.5 插件注册与 tracker

```toml
[build-system]
requires = ["scikit-build-core", "nanobind"]
build-backend = "scikit_build_core.build"

[project]
name = "pennylane-pauliprop"
version = "0.0.4"
dependencies = ["pennylane>=0.45.1,<0.46"]

[project.entry-points."pennylane.plugins"]
"pauliprop.cpu" = "pennylane_pauliprop.device:PauliPropagationDevice"
```

依赖范围是拟定策略；CI 初期精确锁定 0.45.1，发布前再确认整段范围。capabilities.toml 可选，P0 使用明确的 operation/observable/measurement 白名单与验证 transforms；如果添加 TOML，须保证描述与实现一致并使用版本对应 schema，不能把 TOML 视作自动获得 Catalyst 支持。tracker 应记录执行 batch、tape executions、导数调用及 Pauli stats，不把逻辑 shots 记作真实采样。参考官方 Device tracker conventions，禁止双重计数。

### 8.6 显式共享入口

**接口区分：** 普通 tape batch 的 VJP 返回逐 tape 结果；本 shared VJP 是对同一组共享参数的梯度贡献之和，不能替换前者。显式入口的逻辑形状如下。

```text
shared_forward(shared_circuit, product_states, observables) -> [B,M]
shared_vjp(shared_circuit, product_states, observables, cotangents, slots) -> [P]
```

实际 API 命名和 PennyLane/Torch 接入方式由 ADR 确定。必须验证 batch cotangent shape `[B,M]`、非有限值、参数槽位、重复共享参数的链式法则，以及样本顺序。调用者应能确认参数更新后不会复用过期系数。第一版允许 forward 与 backward 分开、backward 重建一次共享 trace，但不能按样本重复重建。

只有样本之间共享相同的后缀门结构、wire 映射、门参数数值、固定噪声概率、observable 定义和微分槽位时才能共享。样本变化仅允许发生在已提取的非训练输入前缀。若同一个用户参数同时出现在输入编码与共享线路，或样本相关参数出现在后缀，必须拒绝该优化入口；不得将参数仅按数值相等误判为可安全共享。

单样本及共享入口见 [ADR](adr/2026-12-13_m11.5-product-state-shared-batch-vjp.md)。B=0 必须拒绝。默认路径保持原状。

### 8.7 M12 显式输入与联合梯度

`shared_input_vjp(suffix, angles, cotangents, *, hadamard=False)` 返回 dx[B,N]。
`shared_vjp(..., return_input_grad=True)` 返回 (dx, dw)，默认 False 保留 dw[P]。
`return_input_grad` 为严格布尔、默认 False，保持旧调用返回一维数组（不改为 tuple）。input-only 使用前向传播，不依赖训练槽位个数；对于合法后缀，即使无训练槽位也应返回正确 dx。joint 在 P=0 时返回正确 dx 与 `[0]` 形状的空 dw（长度为零，而非含一个 0 的数组）；B=1/N=1/M=1 不 squeeze；B=0 与空测量按既有共享规则拒绝。固定噪声概率、observable 系数、shots、后缀广播及其他不支持项沿用既有严格校验；不得通过 input-only 路径绕过非法训练槽位或原始 tape 验证。角度为 finite real `[B,N]`，cotangent 为 finite real `[B,M]`；与现有 wire order 和动态 wire 契约一致，编码独占 wire 显式声明。无损 Hash、无 `product_prefix`、固定实系数 expectation 的限制不变。

**数值接口与框架接口** 低层数值入口接受已绑定的数值（非训练数组），显式 dx/dw 是调用者所需的 VJP 值，不自动连接框架计算图。不应仅删除 `_batch_matrix()` 的 `requires_grad` 检查后直接 `np.asarray()`/`detach()`，造成静默断链。已有 numeric API 的拒绝语义保留；可微输入由下面的专门框架桥接持有原始 Tensor、按需安全提取数值并返回梯度。

可选 differentiable_shared(device, suffix_template, angles, slots, *, hadamard=False)
提供 CPU torch.float64 一阶桥接。slots[P] 按已分解模板的 trainable_params 排列，
调用者在图内构造重复、缩放、取负槽位。保存输入版本和绑定快照，按需选择三种
反向模式。非连续张量保持逻辑顺序。默认无跨调用缓存，显式复用仅按 §8.8 条件启用。
每次调用复制角度值，前后向共享该快照，避免外部 NumPy 别名改变反向求值点。
保留原始角度和槽位的 Torch 版本检查。dual 乘积发现后续严格零或跨 limb 的 Y 时返回零，
无严格零因子的共享梯度按 §7.6–7.7 处理。即使非零 cotangent 等幅，特征尺度与跨测量相消也可能导致有效位丢失。

### 8.8 M13 显式复用草案（T74 后评审，未开放）

默认 shared_forward 返回 values，shared_input_vjp 返回 dx，shared_vjp 返回 dw，
return_input_grad=True 返回 (dx, dw)。保留全部原签名、形状与默认成本。
候选调用 `values, ctx = dev.shared_forward(suffix, angles, return_context=True)`
和 `dx, dw = dev.shared_backward(ctx, cotangents)` 仅描述显式联合训练。
不接受替换 suffix 或 angles，不允许跨 Device 消费，数值接口不自动接入计算图。
超预算显式失败，不得静默切换算法。

Torch 默认继续使用 M12。条件启用后保留角度快照、Tensor 版本检查、非连续布局、
共享/缩放/取负/复合 slots 的经典链式法则。首次反向消费后，retain_graph 的合法
后续 VJP 必须从不可变快照按 M12 重算并单独计数，不能以此掩盖资源异常。
无法保证该语义时仅提供数值路径。冻结分支、空 slots 和 no_grad 不额外建无用
权重 trace，未执行反向的图也必须释放资源。只支持 CPU FP64 一阶。

## 9. Python/C++ 边界、并行和资源

核心接口建议集中在 `execute_batch`, `jacobian_batch`, `jvp_batch`, `vjp_batch`, `execute_and_jacobian_batch`, `execute_and_vjp_batch`, `execute_and_jvp_batch`。每个接口接收已校验的 IR batch 与 Options；不强制所有 tapes 拥有相同 k/p。结果由 C++ owning buffers 承载，Python 转换后拥有明确 lifetime；不得返回指向复用 workspace 的悬空 view。

nanobind 在转换输入后释放 GIL，纯 C++ 计算期间以拥有输入或在绑定调用期间有效的借用输入为界；输出构建和异常翻译前重新获得 GIL。Python 可并发发起独立调用，每次独立持有工作区和结果。设备 tracker 的计数对象不用于并发写入。

设备构造参数 `storage="hash"|"sorted"` 控制独立前向，原生微分使用 Hash。前向和微分按物理宽度选择 1/2/4/8 个 limbs。Sorted 前向采用事务式批量归并并交替复用词条向量。默认 Hash 与单线程。

`threads` 控制一次执行的并行层级。没有活动 tracker 的多 tape 调度以 tape 分配线程。单 tape 以内优先按测量并发，单测量的大型独立前向可按连续候选块生成。不同层级不嵌套启用。候选块按输入顺序归并，梯度 VJP 使用最多 `threads` 行的窗口并按测量顺序加权累加。输出及异常按输入顺序处理。带 tracker 的多 tape 调用按 tape 依次记录，保留已完成 tape 的记录。相同后端、字宽和线程配置的数值顺序固定，跨后端的浮点诊断按容差比较。

`max_workspace_bytes` 的作用域为每个 native tape。并发测量和块级候选共享该 tape 的计量对象。多个 tape 各有独立预算。计量覆盖 native scratch 的实时申请字节，包含已分配容量和分配器收到的请求大小。输入电路表示独立于这项限制，包括已序列化的不可变输入以及 native `BasicCircuit` 的 gate IR 和 Clifford wire 向量。拥有型 API 输出、系统线程栈与运行库内部开销也独立于预算。解析后的 observable terms 作为工作区计入。Tracker 的 `peak_workspace_bytes` 记录每次 native tape 的实测工作区峰值，分开于进程 RSS。并行分配的实际重叠会改变峰值和临界预算下的通过结果。需要稳定的并发执行时保留预算余量，单次观测的并行峰值不能作为后续调用的通过保证。

错误分类：`InvalidCircuit`, `UnsupportedOperation`, `UnsupportedMeasurement`, `UnsupportedGradient`, `ResourceLimitExceeded`, `NumericalError`。在 bindings 映射为明确 Python 异常；公开消息含 gate/tape index 或资源统计，但不包含无关用户数据。禁止 fast-math 默认开启；ASan/UBSan/TSan（支持时）覆盖相位、宽位移、排序归并、并发和生命周期。

当前将抽象类别 `ResourceLimitExceeded` 落地为 `pauliprop::ResourceLimitError` / `pennylane_pauliprop.ResourceLimitError`；决策与字段见 [资源错误 ADR](adr/2026-12-22_resource-error-contract.md)。其余五类显式异常仍按本节目标在后续修订实现。

| 来源 | Python 类型 | 基类 | 公开字段（保留原消息前缀） |
|---|---|---|---|
| C++ `pauliprop::ResourceLimitError`：`max_terms` | `pennylane_pauliprop.ResourceLimitError` | `RuntimeError` | `candidates`、`limit`、`current_terms`、`peak_terms`、`generated_terms`；初始检查含 `stage=initial`，门检查含 `gate_index`、`reverse_index`、`gates` |
| 同上：`max_input_contributions` | 同上 | 同上 | `contributions`、`limit` |
| 同上：`max_workspace_bytes` | 同上 | 同上 | `requested`、`live`、`limit` |
| 同上：`max_gradient_terms` | 同上 | 同上 | `count`、`limit`、`cached`；门步骤另含 `step_index`、`gate_index`、`reverse_index`、`gates`、`stage` |
| 原生调用包装 | 同上 | 同上 | `measurement_index`、`tape_index`、`peak_workspace_bytes` |

`gate_index` 为原始序列化门的零基索引；`reverse_index` 为从最后一个门开始的零基反向遍历位置（含跳过的 no-op）；`gates` 为门总数。`cached` 为检查前已占用的梯度预算口径，等于 `limit - available`，可包含保存的 trace、checkpoint 或当前状态；`stage` 为 `initial`、`reverse_trace`、`checkpoint_replay`、`rewind_forward`、`rewind_undo`、`jvp`，缺省内部值输出 `unspecified`。每个诊断键只追加一次。`measurement_index` 为原生 observable 序号，概率和方差可展开为多个原生 observable；逐测量作用域外的资源错误显式使用 `measurement_index=unavailable`。`tape_index` 为 Python Device 批次中的序列化 tape 序号，由 Device 直接传入原生入口，直接调用原生入口时缺省为 0。

`peak_workspace_bytes` 在设置 `max_workspace_bytes`、请求前向统计或微分传入 `track_workspace=True` 时报告失败时受跟踪工作区的实测峰值；shared 入口沿用原有计数并始终报告。默认无上限、无 tracker、无统计请求的快路径不承担原子计数，字段显式为 `peak_workspace_bytes=unavailable`。该字段是整数或字符串哨兵 `unavailable` 的联合类型，不是始终为整数；消费者转换为整数前必须识别哨兵。该数值只含经过本次 `WorkspaceResource` 的原生临时分配，排除默认分配器拥有的快照/临时对象（如 `HashPauliSum::snapshot_terms()` 的返回向量）、拥有型输出、线程栈、运行库开销和进程 RSS，不表示进程总内存。重复诊断字段保留首个值，后续注释不覆盖已记录失败。资源错误不返回部分结果，失败调用不写 tracker，worker 回收后翻译为上述 Python 类型。

### M11.5 工作区和统计

沿用 `max_terms`、`max_input_contributions`、`max_gradient_terms`、`max_workspace_bytes`。在新 shared 调用中明确资源作用域：每次 shared 调用中，一个共享逻辑任务对应一个共享原生工作区，所有适用的存活 trace、checkpoint、dual、batch 收缩临时缓冲和 worker 窗口受同一 PMR 上限约束；Python 输入/输出等排除项按现有契约逐项声明。不能通过把大缓冲转入非 PMR 容器绕过预算。

对每个计数明确逻辑测量与 native observable 的区别、每次调用还是每个样本的口径。建议诊断（命名可调整）：

```text
peak_terms_shared_suffix
peak_terms_inside_encoding (旧路径 profiling)
terms_at_encoding_boundary
gradient_trace_entries / peak_live_gradient_entries
peak_workspace_bytes
native_propagations
reverse_sweeps / trace_builds
recomputed_steps
batch_size
batch_contraction_time
```

`recomputed_steps` 继续只计实际 replay 的非 no-op 门数，不乘样本数；逻辑传播统计不因 checkpoint 重放而重复计数。区分前向调用与 backward trace 构建。拒绝空 batch。预算失败不得返回部分结果；必须验证同一 Device/资源的重试。

逐调用累计实际 native 任务、trace 和 sweep 次数，峰值取最大值。维持单层并行、GIL 释放和 worker 回收规则。输入线路、局部态输入及 Python I/O 排除，收缩暂存必须计入。

### M12 并行与统计

1. 局部特征和导数 `O(BN)`；每个 worker 的前后缀 scratch 为 `O(N)` 或实际 Pauli weight。允许每个 measurement worker 拥有受预算约束的 `[B,N]` 局部 dx（或有界分块）；最多 `threads` 行/窗口，按测量顺序归约。不得默认物化 `[B,M,K,N]`、`[B,M,N]` 全部导数或无界 `[B,K]` 特征矩阵。完整 Jacobian 不是 API 必需产物。
2. 单次 shared 调用沿用同一 native PMR scope，局部特征、梯度 scratch、worker 输出暂存、checkpoint、trace、support、dual、重放均按既有规则计入。拥有型最终输出及明确的不可变输入排除项不变；不能把工作缓存伪装成输出逃避计量。所有维度乘法、索引、计数和字节计算检查溢出。`max_gradient_terms` 约束适用的权重梯度 trace/support；input-only 不构建这些对象，继续遵守传播词条及 PMR 上限，不人为使用无关 trace 预算。默认上限不提高。
3. 优先沿用 measurement-level ordered windows；不新增嵌套并行。按固定 Pauli 词、样本、测量次序累加；不得对共享 dx/dw 进行无序 atomic FP 加和。不同线程数下同一路径的数值/异常顺序维持 SDS 契约；预算临界峰值随并发分配重叠变化的既有限制仍成立。
4. Native 输入完成转换及所有权校验后释放 GIL；纯 C++ worker 不触碰 Python/Torch 对象，返回和异常翻译重新获得 GIL。失败必须回收 worker、释放 PMR/trace、不返回部分 dx/dw；同 Device/同资源重试成功。活动 Tracker 不进行并发写入。checkpoint move-only 等已整改所有权约束不可退化。
5. Full trace 默认，joint/weight-only 显式 checkpoint 可重放；input-only/forward 不重放。重放不重复输入收缩、不改变逻辑传播统计、不乘 batch 数。间隔 1/单段可能不节省内存，保持 M10 契约。

M12 Tracker 按下表计量。

| 字段 | 计量口径 |
|---|---|
| `native_propagations` | 每次调用完成的 native observable 初始传播数；B 不重复计入 |
| `trace_builds` / `reverse_sweeps`（如提供） | weight/joint 每 observable 一次；input-only 为零 |
| `recomputed_steps` | checkpoint 实际非 no-op 重放次数；input-only/forward 为零（按既有缺省字段规则记录） |
| `input_vjp_contractions` | 成功完成 input contraction 的 `(sample,native observable)` 数，正常完整调用 B×M；非 Pauli 项数或 FLOPs，零 cotangent 任务口径明确 |
| `shared_batch_size`（沿用 `batch_size`） | 本次调用实际共享样本数 B |
| `peak_workspace_bytes` | 同次调用 PMR 峰值，含新增临时梯度缓冲 |
| `shared_batch_used` / `shared_batch_fallback_reason` | 仅自动 dispatch 立项时记录；原因不含用户数据 |

普通 Device 的 executions/derivatives/batch 等框架逻辑计数不擅自重定义。对失败计数、历史字段是否存在及批次记录顺序沿用已有规则并测试；不得用 executions 减少替代真实 native 工作量证据。

### M13 生命周期与跨阶段预算（条件契约）

上下文为不可复制、可移动的不透明句柄，持有地址稳定且最后析构的 native resource。
独立拥有门、参数、物理槽、测量、wire 顺序、噪声、角度、H 标志、配置和精度快照。
禁止悬挂调用栈或临时 PMR 的借用、隐式 allocator 复制、无预算深拷贝及全局缓存。

- ready → in-use → consumed。消费前检查归属、形状、有限性和动态范围，非法权重
  保持 ready。拒绝重复、关闭后或并发消费。中途资源或 worker 失败进入 invalid，
  释放状态后可重新 forward。显式 close 或析构释放，不与执行中的消费竞争释放。
- 独立上下文可并发。释放 GIL 前完成转换和所有权建立，worker 不访问 Python。
  异常先 join，再按测量顺序报告首错，不返回部分结果或成功统计。
- 每个上下文的 max_workspace_bytes 统一计入所有测量的保留状态及实时 scratch，
  包含建轨、空闲、重放、dual 和 worker。沿用原有最终输出与不可变输入排除范围，
  不把缓存当输出或移到普通堆。max_gradient_terms 仍按每测量计量。
  不默认构造 B×K 或 B×M×K×N 矩阵。多张图的总内存可累积，另测 RSS。
- Tracker 分阶段报告 native_propagations、recomputed_steps、context_reused、
  peak_workspace_bytes，初始 pauli_stats 只记一次。retained_context_bytes 为前向
  返回且无 scratch 时的保留值，context_lifetime_peak_bytes 为全生命周期实时峰值，
  不相加阶段峰值。逻辑 executions 与实际传播分别计数。

## 10. 仓库与构建组织

```text
pennylane-pauliprop/
├── CMakeLists.txt
├── CMakePresets.json
├── pyproject.toml
├── LICENSE / NOTICE
├── docs/
│   ├── SDS.md
│   ├── adr/
│   └── algorithms/
├── cpp/
│   ├── include/pauliprop/
│   │   ├── algebra/      # word, phase, commutation
│   │   ├── storage/      # hash, sorted, traits
│   │   ├── ir/           # operation, circuit, observable, options
│   │   ├── kernels/      # Clifford, rotation
│   │   ├── propagation/  # engine, overlap, truncate, stats
│   │   ├── differentiation/  # forward, cached reverse, rewind
│   │   └── runtime/      # batch, workspace, results
│   ├── src/
│   ├── bindings/
│   └── tests/
├── pennylane_pauliprop/
│   ├── __init__.py
│   ├── device.py
│   ├── preprocess.py
│   ├── serializer.py
│   ├── results.py
│   └── options.py
├── tests/                # Python integration + numerical oracle
├── reference/julia/       # Manifest/Project + fixture export
├── benchmarks/            # C++ microbenchmarks + Python end-to-end
└── .github/workflows/
```

CMake 目标：`pauliprop_core`（不依赖 Python）、`_core`（binding module）、`pauliprop_tests`、`pauliprop_bench`。构建开关：`PAULIPROP_BUILD_PYTHON`, `PAULIPROP_BUILD_TESTS`, `PAULIPROP_ENABLE_OPENMP`, `PAULIPROP_ENABLE_SANITIZERS`；M2 基础 benchmark 目标 `pauliprop_bench` 由 `PAULIPROP_BUILD_BENCHMARKS` 控制。Catch2、Google Benchmark 仅为开发依赖；第三方依赖锁定版本并记录许可。平台支持和验证职责见 §10.1。默认 wheel 不要求 Julia 或网络下载运行时；安装后在干净环境验证 import 和插件发现。

### 10.1 平台支持与验证职责

| 等级 | 环境 | 验证职责 |
|---|---|---|
| S1 正式分发 | manylinux_2_28 x86_64、macosx_15_0_arm64 | 每个平台的 CPython 3.12、3.13、3.14 均从同一 sdist 构建并 repair，隔离安装六个实际 wheel，检查精确平台标签、动态库和原生设备执行。完整回归抽样见 R02-05 |
| S2 开发与复现 | macOS arm64、Ubuntu 24.04 WSL2 x86_64 | macOS 主线开发，WSL2 独立 Linux 源码构建、隔离 wheel 冒烟、缺陷复现和同机性能回归。WSL2 结果归入 Linux 本地证据 |
| S3 原生可行性 | Windows x64、Linux aarch64、Intel macOS | 原生 CPython 3.13 构建与隔离安装，验证扩展加载、QNode 及异常行为；当前候选工作流要求三项通过，正式候选只收录 S1 wheel |
| S4 未验证 | 其他平台或组合 | 兼容性由独立验证与 ADR 决定 |

合并验证由 GitHub 托管 CI 执行。Linux x86_64 和 macOS arm64 运行质量门禁，
Linux 运行 ASan/UBSan，并发改动在支持环境补 TSan。WSL2 本地运行
`source scripts/dev-env.sh && ./scripts/check.sh`，并按变更风险执行
`./scripts/check-core.sh core-test-sanitized` 或 TSan。WSL2 的本地 wheel
与基准是补充证据，官方 manylinux wheel 和原生 Windows 各按自己的矩阵验收。
实际测试结果和分支保护状态记录在 [CONTEXT.md](https://github.com/espREssOOOHHH/pennylane-pauliprop/blob/develop/CONTEXT.md)。
S3 升级为 S1 时须用 ADR 明确最低 OS、ABI、支持的 Python 版本及候选校验规则。

## 11. 测试计划与验收矩阵

数值对照 `default.qubit` / 独立 dense matrices（小规模），Julia v0.9.2（同 gate、角度、截断、初态），固定噪声对照 `default.mixed` 及解析端点。随机测试固定 seed，保存失败 fixture。FP64 初始容差：小型无损电路 expectation atol=1e-10, rtol=1e-9；解析梯度 atol=1e-9, rtol=1e-8。深电路按误差累积与规模重新评审，不自动放宽测试；有限差分用独立 h sweep（如 1e-3…1e-7），不以单个 h 作为精确 oracle。

| ID | 测试 / 验收条件 |
|---|---|
| T01 | I/X/Y/Z 全部 16 对乘积及相位，对照矩阵 |
| T02 | 随机 2–6 wires 多词乘积、对易、weight、相位结合律 |
| T03 | 63/64/65/127/128/129/255/256/257/511/512 边界及未使用位清零 |
| T04 | 字符串序列化、wire label 重映射、非连续/字符串 wire 与端序 |
| T05 | Hash/Vector 重复词合并、查找、相消、空和、排序唯一性 |
| T06 | 随机容器一致性，插入顺序变化仍满足数值容差 |
| T07 | Clifford 一/二 wire 全部 Pauli 映射；逆门恢复 |
| T08 | 随机 PauliRotation 与显式矩阵对照，含 θ=0,π/2,π |
| T09 | 2–12 wires 随机电路期望值与 Julia、default.qubit 对照 |
| T10 | 合并后截断：0.006+0.006、阈值 0.01 保留；相消后删除 |
| T11 | 阈值等于、weight 等于、零门、无损配置、误差界检查 |
| T12 | 资源上限、整数溢出、NaN/Inf、非法输入均明确报错 |
| T13 | BasisState 子集与全零初态；X/Y overlap=0；Z 符号 |
| T14 | Hamiltonian、Identity、重复项、负系数、多个测量 |
| T15 | 近似下不同测量独立传播；不支持测量/初态拒绝 |
| T16 | `pip install` 后 `qml.device('pauliprop.cpu')` 成功 |
| T17 | tape 批次、广播展开、不同 k/p、单 tape、空参数/空 batch |
| T18 | Rot/controlled 等门分解后的数值与经典链式法则 |
| T19 | shots、不受支持的 noise、MCM、可训练 observable、不可分解门拒绝 |
| T20 | `parameter-shift`、`finite-diff` 在 exact 模式对照 default.qubit；近似模式策略验证 |
| T21 | `RX(θ); expval(Y)` 在 θ=0 得 f=0,g=-1；所有梯度路径不能误判 exact |
| T22 | 多门系数相消后的非零导数；结构性零词保留 |
| T23 | Forward JVP vs Cached Reverse Jacobian @ v；随机 directions |
| T24 | `dot(Jv,w)=dot(v,Jᵀw)`；多测量、零 cotangent |
| T25 | local 截断：固定选择结构有限差分、临界诊断、weight mask |
| T26 | Rewind 与 Julia 同配置比较，同时记录与 exact/local 梯度差异 |
| T27 | Rewind 在特殊角、相消、深电路误差曲线；无证据不开放 exact |
| T28 | Rewind 不支持的语义/noise/JVP 组合拒绝；联合执行一致性 |
| T29 | QNode 共享参数、分解参数、非连续 trainable slots |
| T30 | Autograd、Torch、JAX（非 JIT）一阶 grad/Jacobian smoke tests |
| T31 | 0.45.1 Device result contract、config flags、tracker 与异常行为 |
| T32 | Hash/Vector、1/2/4/8 threads 对照；重复运行稳定 |
| T33 | ASan/UBSan；支持时 TSan；GIL 并发与生命周期 |
| T34 | 可复现 benchmark 生成原始 JSON/CSV，不要求所有 workload 加速 |
| T35 | 干净 wheel 环境无 Julia；Linux/macOS 目标 CI |
| T36 | 许可证/NOTICE、README 能力表、梯度语义与已知限制；候选目录仅包含声明的产物，每个正式 wheel 的文件名和内部 WHEEL 必须使用同一个指定标签，SHA-256 清单覆盖来源记录和所有分发包 |
| T37 | 两种固定概率通道的 Heisenberg 映射；Hash/Sorted、概率边界、跨 limb 张量项及多测量与 default.mixed 对照 |
| T38 | 对含固定通道的电路验证旋转参数的 Exact Jacobian/JVP/VJP，以及有损传播的固定掩码导数 |
| T39 | 拒绝非法概率、可训练概率、不可逆通道的 Rewind 及不受支持的通道；检验稀疏候选归并、门级截断和工作区资源限制 |
| T40 | 计算基概率与 default.qubit/default.mixed 对照；固定和动态 wires、边缘化、显式 wire 顺序、512-wire 稀疏电路 |
| T41 | 混合测量、广播、串/并行与 Tracker 返回结构；Hash/Sorted 共用现有资源检查 |
| T42 | 拒绝超宽测量、旋转基、shots、有损概率及 Rewind 概率梯度；保留预算超限错误 |
| T43 | 概率 Jacobian、JVP、VJP 与独立 oracle 对照；混合测量、联合执行及空槽位 |
| T44 | 小规模 Pauli 和方差与 default.qubit/default.mixed 对照；恒等偏置、混合结果、有限项数及资源边界 |

M9 至 M11 的噪声与 checkpoint 验收如下。

| ID | 测试 / 验收条件 |
|---|---|
| T45 | M9 各通道的 I/X/Y/Z 独立 Kraus 或解析 oracle，覆盖 p=0、0.25、0.5、1、系数为零与符号翻转，覆盖 63/64、127/128、255/256 跨 limb 及 Hash/Sorted 一致性 |
| T46 | 真实 noisy QNode 验证通道两侧旋转参数非退化的 Exact Jacobian/JVP/VJP、结构零保留、联合执行及转置恒等式；Local 对实际截断用独立固定掩码及 h sweep 检验 |
| T47 | 非有限/越界/非标量概率、训练概率、非法 wire/slot 与异构 batch 拒绝，所有现有梯度入口一致；零概率通道仍触发截断，Rewind 拒绝 |
| T48 | 带新增噪声的反序 wire 概率、期望和方差混合输出，固定/动态 wire、跨 limb、独立测量掩码、候选相消、PMR 边界及同设备失败后重试 |
| T49 | 旧通道逐门日程及 T01–T44 回归，Linux/macOS 质量门禁与 Linux sanitizer 通过，记录旧、新通道 Release 单线程和四线程性能 |
| T50 | checkpoint 间隔 1/2/4/大于门数，空/单门和不整除分段、no-op、共享槽位、结构零与多字宽；Exact 梯度对照 full trace 和独立 oracle |
| T51 | Local replay 的实际系数/weight/组合截断、等于阈值、相消和非幺正 Z→I；独立验证每个测量的掩码、结构支持与边界诊断 |
| T52 | checkpoint 与 replay 的 PMR/词条预算临界点、并行窗口、1/2/4/8 线程、异常清理与重试；运行 ASan/UBSan 和受支持的 TSan |
| T53 | 实际 QNode 的原生单独和联合 API、标量与概率混合结构、空槽位、异构 batch 和框架回归；JVP 保持 Forward AD，检查配置拒绝规则及 Tracker |
| T54 | full trace 与 checkpoint 深度、宽度、参数和测量数扫描，覆盖无噪 Exact 和含噪 Local，保存 time/RSS/PMR peak/误差/重算步数及 OOM、超时 |
| T55 | 固定双线通道的 16 个局部 Pauli 完整映射，与独立 Kraus oracle 对照，覆盖 p=0、0.5、1、非对称词、wire 顺序、跨 limb |
| T56 | 双线噪声纠缠电路的 Exact/Local 梯度、结构零、固定掩码及多测量 JVP/VJP，与独立 dense 或 `default.mixed` 对照 |
| T57 | 非法或重复 wire、非法或可训练概率、Rewind、未知通道拒绝；检查零概率日程、资源上限、失败后重试及混合测量回归 |
| T58 | 用实际目标电路记录误差、时间、RSS、PMR 及候选数；既有 T 用例全回归，Linux/macOS 门禁及公共接口 ADR 齐备 |
| T59 | Product-state overlap：独立 dense oracle 对照完整输入编码和直接 overlap；H/RY 门序、非对称角度、零/特殊角、I/X/Y/Z、固定/动态 wire、非零 BasisState（若支持）、1/2/4/8 limb 边界；不支持的前缀显式拒绝。 |
| T60 | Product-state Exact 梯度：与旧完整线路及独立解析/dense oracle 对照 Jacobian/JVP/VJP；零 primal 非零导数、跨门相消、共享参数、固定噪声（至少 M7/M9 代表性通道；M11 双线若在共享路径支持则必测）、checkpoint None/1/2/16/大于有效门数，验证 no-op 及重放统计。 |
| T61 | Shared Batch Forward：B=1/2/8/16/32/64，样本差异、重复样本、多个不同 observable、非对称 wire、跨 limb；与逐样本原路径对照；断言实际共享传播次数与 B 无关。 |
| T62 | Shared Batch VJP：与逐样本 VJP 按固定顺序求和、独立 Jacobian 转置乘积及损失中心差分对照；随机、有正负、全零及相消 cotangent；空参数、共享变量、结构零、独立测量及 checkpoint；断言 trace/reverse 次数与 B 无关。 |
| T63 | 接口及资源：拒绝非法 shape、非有限输入、非法 wire/slot、训练输入编码、非共享后缀、Local/Rewind；普通 tape batch 契约不变；1/2/4/8 线程、PMR 及词条临界值、收缩/重放/worker 失败后同资源重试、GIL 释放与 sanitizer。 |
| T64 | 真实训练：冻结 32 样本、48 逻辑测量、16 参数 workload；同初态、同数据、同损失与优化器设置，对照旧路径的输出、loss、梯度及至少一次 optimizer step；优先验证真实使用框架，明确其他框架的支持与拒绝范围。 |
| T65 | 性能与完整回归：双平台 Release 同机配对，保存原始样本、逐门峰值、RSS/PMR、时间和误差；T01–T58 既有回归、Linux/macOS quality、ASan/UBSan 及适用 TSan；验证隔离 wheel 的新增入口及旧 API。 |
| T66 | 局部/乘积态导数：H/RY 门序、I/X/Y/Z、一个/多个零因子、特殊角度、相消和可表示极值；固定/动态 wire、1/2/4/8 limb 边界（含 512 稀疏宽度）。独立解析及高精度/带尺度 oracle；不得使用除零或阈值捷径 |
| T67 | Native Input VJP：B=1/2/8/16/32/64、不同样本与重复样本、多测量、正负/零 cotangent、空训练槽位；有/无 H，固定单线及 M11 双线噪声。与小规模独立 dense、逐样本参数移位及损失中心差分对照；input-only trace/replay=0，initial sweep=M |
| T68 | Joint Input & Weight VJP：dx/dw 与各自独立 oracle、一阶链式求导、权重结构零；checkpoint None/1/2/16/大于有效门数，含 no-op。joint 与 input-only/weight-only 数值一致；每 observable 仅一次初始 sweep，保留逻辑统计；P=0 形状正确 |
| T69 | 接口、资源及并行：非法形状/值/wire/slot/训练噪声/不支持模式；线程 1/2/4/8，PMR 精确串行边界，收缩、replay 和 worker 失败。无泄漏、无部分结果、同资源/同 Device 重试；真实 nanobind GIL、ASan/UBSan 与适用 TSan；不同线程的确定性及异常顺序 |
| T70 | Torch CPU FP64 一阶：非 leaf angles、经典编码器、共享/复合槽位、重复参数、非平凡 loss reduction、冻结输入或权重、非 contiguous 张量策略、重复调用及 optimizer 更新。与独立 `default.qubit`/`default.mixed` 或显式逐样本参考比较 loss、dx、dw、经典参数梯度与更新；无静默 detach 或 dtype/device 错误 |
| T71 | 条件立项：PennyLane broadcast fast path、原始 tape eligibility、框架 shape、经典链式求导、合法 fallback、非法请求拒绝。真实 QNode 与 `qml.execute` 测试；B=4 用户最小例及多测量例证明确实共享；若延期明确标记，不宣称通过 |
| T72 | 真实训练与配对性能：用户 Butterfly/融合电路与真实输入，固定参数、样本、loss、优化器、线程、预算、checkpoint。输入 shift=0、joint 初始传播=M、误差门槛通过；原始逐例采样、统计和实际训练步骤达到预登记目标 |
| T73 | T01–T65 完整回归、M12 已立项验收、Linux/macOS quality、sanitizer、隔离 wheel；旧 API 与可选依赖安装。最终 SHA/环境/skip 原因/日志，新增 wheel smoke；无新阻塞问题，不将本地 WSL2 wheel 等同正式 manylinux 或 Windows 验收 |
| T74 | 必做。按 §12 双平台真实 32Q B32/B96 对照、同 wheel 消融、分项与整步归因、内存及实施决策。补充 T72，不自动关闭旧项 |
| T75 | 条件。dense 与 M12 无缓存对照 values/dx/dw，H/RY、零因子、结构零、固定噪声、跨 limb、空/共享 slots；checkpoint=None/1/16/大于有效门数，验证初始传播 M/0 与独立 replay |
| T76 | 条件。全测量 retained+scratch 临界预算，构建/terminal/replay/worker 失败与重建、关闭/丢弃/并发消费、1/2/4/8 线程、GIL、ASan/UBSan 和适用 TSan。Torch 启用时覆盖重复反向、冻结、别名、非连续输入、链式法则、sum/mean、AdamW、高阶拒绝及多图 |
| T77 | 条件。双平台 32Q 总量子层成本、16Q 回归、T01–T73 已启用项、旧 API、远端 CI 和隔离 wheel；未达门槛不交付复用功能 |

小规模良态 oracle 建议起始容差 `atol=1e-12, rtol=1e-10`，梯度有限差分使用独立 h sweep 并按参考误差设定容差。真实 workload 在 profiling 后预登记 max absolute error、relative L2（零向量单独处理）和梯度方向误差；不得事后为通过而放宽。

额外关键 fixture：`RY(θ)|0⟩` 的 Z 期望值 cosθ、梯度 -sinθ；`RX(θ)|0⟩` 的 Y 期望值 -sinθ；Bell state XX=1、YY=-1、ZZ=1；共享变量 `RY(x); RY(x)` 的 Z 梯度 -2sin(2x)。测试近似 VJP 不误用合并 observable。有限差分对照固定 mask 时，应同时确保 ±h 两侧 mask 相同，否则此测试不能证明 local gradient 错误。

## 12. Benchmark 与性能验收

采用 microbench + end-to-end 两层。基线为 Julia v0.9.2（JIT warm-up 与 steady state 分离）及 statevector 的 default.qubit/lightning.qubit（仅可承受规模）。比较同一精度、线程数、初态、门序列、observable、截断及误差预算；当梯度语义不同时必须分组呈现，不以更粗糙近似换取虚假 speedup。

| workload | 规模建议 | 关注点 |
|---|---|---|
| 随机 Clifford | 32–512 wires | gate kernel、位宽、分支不增长 |
| Clifford+T | 16–128 | 分支、归并、内存带宽 |
| 1D/2D TFIM | 16–256 | 局部 observable、截断误差 |
| QAOA | 16–128 | 共享参数、多 observable |
| HEA/QCNN | 8–128 | 梯度、不同深度与局部结构 |
| 有噪声电路（P1） | 小规模起步 | PTM 与不可逆梯度 |

测量 forward/gradient wall time、peak RSS/workspace bytes、term count、吞吐率、discarded stats、相对 L2/最大绝对梯度误差、方向 cosine（零向量需单独标记）、VQE 优化 loss。保存硬件、编译器、flags、commit、seed、运行配置、warm-up、样本数量及原始记录。建议每个 case 预热后至少 5 次计时，报告 median 与离散程度。对 OOM/超时明确标注，不能省略失败 case。无损只执行资源允许的子集；近似按误差–时间–内存 Pareto 前沿比较。

P0 性能验收：至少完成单线程和多线程报告；C++ 核心与 Python overhead 分开；记录与 Julia 对比，不预设固定 speedup。验收阈值应以受控主机的实测基线为依据，并在优化前登记。P1 可要求代表性 workload 有确定、可复现的改进且数值精度不退化。

macOS arm64 与 WSL2 Linux x86_64 各自做新旧提交的同机配对。记录 OS、CPU/vCPU、
内存、WSL2 资源限额与 swap、编译器和并行设置。M9 之后的性能验收使用
Release 构建、至少两次预热和五个稳态样本，报告中位数与 MAD，并区分
RSS 和原生 PMR 峰值。共享 CI runner 做性能冒烟，性能结论使用受控主机的数据。

### M11.5 训练验收

#### 不依赖机器性能的硬性指标

- Exact 数值及接口契约不退化；T59–T64 均通过。
- 已提取输入编码前缀不再进入 Pauli 展开和 trace/replay。
- 对共享后缀的单个 forward 调用或单个 VJP 调用，每个 native observable 仅需一次逻辑传播/trace（checkpoint 的 replay 额外计数）。
- 若 48 个逻辑测量恰好各对应一个 native observable，则 B=32 时每个阶段的传播任务从 1,536 降为 48；若测量 lowering 不同，按实际 native 数量 M_native 比较 B×M_native 与 M_native。该指标不是 32 倍端到端加速承诺。
- 不物化无界 B×S 特征矩阵，不绕过预算或吞没异常。

#### 拟议性能目标（M11.5-0 后在 ADR 预登记）

| 指标 | 初步目标 |
|---|---|
| B=32 端到端训练 step | 相对同机 M11 Exact baseline 至少 2× 加速 |
| 单样本峰值原生工作区 | 争取降低 ≥50%；若 217.6 MiB 基线可在同配置重现，则约 ≤108.8 MiB |
| Pauli 峰值项数 | 依据逐门归因登记；无编码展开是硬条件，不能预设参数化后缀的项数下降比例 |
| 梯度词条预算 | 争取在默认 100 万下完成；若后缀本身仍超过上限，报告原因和实际需求，不通过默默提高默认值过关 |

这些不是当前已实现的收益。若达不到已登记的性能门槛，记录瓶颈、正确性、失败和权衡，依据 ADR 决定继续优化或缩小交付范围，不得宣称完整 M11.5 性能验收通过。

#### 基准方法

同一平台配对：M11 原始完整编码逐样本路径、单样本乘积态路径、Shared Forward、Shared VJP；使用相同参数、数据、测量、精度、线程预算、资源上限和等价 loss reduction（sum/mean 不得混淆）。分别报告 native kernel、前向+VJP 和完整训练 step 时间，避免把单次共享传播和完整训练耗时直接相除。

至少 B=1/8/32，线程数 1/4（可按硬件扩充），固定 checkpoint None 与代表性间隔，另报告单段/间隔 1 的无收益边界。每例至少两次预热、七次正式采样（或现行 SDS 更严格要求），记录 median/MAD、PMR、每例独立进程 RSS、实际传播/trace/replay 次数及误差。OOM、预算失败、超时均保留。记录完整 commit、编译器、Release flags、CPU/vCPU、内存、WSL2 限制和依赖版本。禁止跨平台绝对时间相除充当优化加速比。

macOS arm64 与 WSL2/Linux x86_64 做本地开发与受控性能复验；GitHub Actions 做合并门禁；正式 manylinux 与原生 Windows 验收仍按现行 SDS 独立进行，WSL2 不替代它们。

### M12 配对性能

#### 1 硬性算法指标

- 不再生成 2BN 组偏移输入，不调用额外 Parameter Shift；不得隐式回退到逐样本梯度。
- joint 每 native observable 仅一次初始传播及一次权重 reverse sweep；input-only 无 trace/replay。checkpoint 实际 replay 另计。
- 不物化随 `B × K × N` 增长的完整导数矩阵；遵守真实 PMR/词条限制。
- 保持 FP64 Exact 数值及链式求导契约，不通过提高默认预算或减少测量/参数来过关。

#### 2 基准基线和候选目标

基线不是 M11 完全逐样本路径，也不是默认 qubit 模拟器，而是当前用户实际使用的 v0.0.6 + Shared Forward + 批量 Parameter Shift 输入梯度 + Shared Weight VJP 端到端实现。M11 旧路径可作为历史补充，不能用于计算 M12 新增加速比。

| 指标 | 候选目标，M12-0 后预登记 |
|---|---|
| 原生 input VJP 对现有完整 Shift 输入梯度路径 | 至少 5× 加速 |
| joint 量子 backward 对现有 input Shift + weight VJP | 争取 ≥2× |
| 完整训练 step 对当前 v0.0.6 工作流 | 至少 1.5× 作为初始目标 |
| 峰值工作区及 RSS | 报告配对数据，不预设未经 profiling 证明的百分比；不允许无界特征/导数矩阵 |
| 精度 | 预登记绝对/相对误差与病态输入策略；loss、dx、dw、经典梯度、优化器更新一致 |

这些是候选目标，不是已经测得或无条件承诺的收益。必须在优化前用真实样本确认计时边界、硬件及基线，再通过 ADR 登记。若未达到登记目标，保留所有结果，说明瓶颈并决定继续优化或缩小交付范围；不可在事后任意放宽目标并声称通过。

#### 3 配对方法和最小矩阵

真实 B=32、N=16（用户报告）；M/P 由实际 Butterfly 脚本核实，历史 M=48/P=16 仅作为合成/历史参考，不假设新 workload 完全相同。固定输入数据、参数、测量、随机 seed、optimizer state、loss sum/mean 及预算。对照 A=旧 Shift+weight，B=new input-only+weight（分开，归因用），C=joint，D=完整 Torch 桥接训练 step。记录全部路径的实际传播、trace、replay、输入收缩、前向和 backward 次数；旧 Shift 若分块，记录块数和实际传播次数。

最小性能矩阵：macOS arm64、WSL2 Linux x86_64 各自同机 Release；B=1/8/32，线程=1/4，checkpoint=None 与代表性间隔，含小规模正确性和真实 workload。先至少两次预热、七次正式采样（或最新 SDS 更严格要求），保存全部样本、median/MAD、同次调用 PMR、独立进程 RSS 高水位、数值误差、OOM/超时/预算失败。固定 BLAS 线程，记录 CPU/vCPU、内存、WSL2 资源限制、编译器、flags、依赖、完整 Git SHA、wheel/hash、训练脚本及数据指纹。比较同机时间，不直接用跨平台绝对时间相除。量子 forward、input backward、weight backward、joint backward 和完整训练 step 分别计时，不能把单一收缩 kernel 加速当作整模型加速。

真实脚本/数据尚未取得时，仅可完成合成正确性及预研；明确 T72 待验收，不将 B32 合成数据或 62.8× 历史报告代替真实结果。M11.5 尚未关闭的 T64/T65 应另行保留。

### M13-0 配对与条件门槛

固定真实样本、线路、测量、参数和物理槽映射、loss reduction、优化器及预算。
macOS arm64、WSL2 x86_64 各自同机 Release 配对。16Q 回归、32Q 主测，
B=1/32/96，线程 1/4，checkpoint=None 和预登记的适用间隔（候选 16）。
每例至少预热 2 次、正式 7 次，独立进程或受控交错，保留原始样本、median/MAD
与失败点（超预算、OOM、超时）。不同电路独立比较。

| 路径 | 用途 |
|---|---|
| A | 正式 v0.0.6 批量 Shift 输入梯度与 Shared Weight VJP，历史对照 |
| B | 同一 M12 Release wheel 分开调用 input-only 与 weight-only，供消融 |
| C | 同一 wheel 的 forward + joint backward，数值复用基线 |
| D | 同一 wheel 的 differentiable_shared 真实训练，保留 encoder 图和物理槽映射 |
| E | 条件 PoC，仅与对应 C/D 比较，计入创建、消费和释放 |

归档提交或源码摘要、wheel SHA-256、实际导入路径与版本、编译器及 flags、硬件、
内存、线程和 WSL2 限制、数据/模型/脚本指纹、调用路径和完整配置。先校验身份、
样本完整性、有限性与 M12 逐元素容差，核对 values、loss、dx/dw、经典梯度和更新。

分开无插桩计时与诊断。逐测量记录初始传播、支持更新、trace/边界保存、输入收缩、
dual seed、反向/重放、转换和调度。记录 B/N/M/P、有效门、逐门项数和 Pauli weight
分布，区分峰值项、终端非零项与结构支持。记录传播、重放、PMR、RSS。整步嵌套
剖析 encoder、融合、量子前后向、loss 与优化器，不用独立中位数相减归因。

先估计可消除的重复工作和跨测量保留成本，再决定是否试做 E。候选门槛须在测量前
登记。相同线程、预算和精度下，真实 32Q B32/B96 至少一个预选代表负载的总量子层
时间下降 ≥15%，另一个退化 ≤5%（结合 MAD），实时 native PMR 峰值 ≤基线 1.5 倍
且不超过硬预算。报告完整 step、无反向丢弃与多图 RSS。替代门槛须在编码前获批，
保留原始结果，不沿用 16Q 整步目标推断 32Q 收益。

## 13. 实施里程碑与 Definition of Done

| 里程碑 | 产物 | 退出标准 | 粗略单人工作量 |
|---|---|---|---|
| M0 | 仓库、工具链、依赖锁、上游 fixture 脚本、ADR | 核心库/Python 扩展能独立编译；上游许可和版本核查 | 3–5 天 |
| M1 | Pauli Algebra、Hash/Vector 容器 | T01–T06；ASan/UBSan；相位 convention 冻结 | 1–2 周 |
| M2 | exact/approx 原生 C++ propagation、统计、初态/observable | T07–T15 的原生部分；Julia 逐门 oracle 对照；基础 benchmark。T09 的 default.qubit 端到端对照及 T15 的 Python 拒绝验收在 M3 | 2–3 周 |
| M3 | Device 插件、serializer、preprocess、PennyLane transforms | T16–T20、T09 的 default.qubit 端到端对照、T15 的 Python 拒绝验收；完整 QNode + VQE 示例 | 1–2 周 |
| M4a | Forward AD 与 Cached Reverse，JVP/Jacobian/VJP | T21–T25、T29–T31；结构 support 证明及测试 | 2–3 周 |
| M4b | Rewind 近似梯度、诊断、上游对照 | T26–T28；论文与固定源码审查；不混淆梯度语义 | 1–2 周 |
| M5 | 并行、融合/归并优化、内存复用 | T32–T34；无数值退化；性能报告 | 2–4 周 |
| M6 | 发布候选、轮子、文档、许可与测试矩阵 | T35–T36；全部 P0 验收；已知限制公开 | 1–2 周 |
| M7 | 固定概率单线退极化与振幅阻尼的解析传播和一阶梯度 | T37–T39；default.mixed 对照；候选数及截断契约一致 | 待估计 |
| M8 | 小规模计算基概率及其一阶梯度、解析 Pauli 和方差 | T40–T44；保持精确传播、wire 顺序和资源计量契约 | 待估计 |
| M9 | 固定概率单线噪声扩展 | T45–T49，保留 T01–T44；拆成 M9a、M9b | 待估计 |
| M10 | Cached Reverse profiling；有依据时实现 checkpoint/recompute | 先定位瓶颈，满足实施条件后执行 T50–T54 | 取决于 profiling |
| M11 | 纠缠层后的固定双线相关 XX 翻转 | T55–T58，既有能力全回归 | Bell 奇偶校验与独立 Kraus oracle |
| M11.5 | Product-State Encoding & Shared Batch VJP | T59–T65 | 真实训练与双平台配对证据 |
| M12 | 原生 input/joint VJP 与 Torch | T66–T73，T71 条件启用 | 真实训练及回归 |
| M13 | 32Q 验证与共享执行复用决策 | T74 必做，T75–T77 条件启用 | §13.8 |

估计约 3–5 个月量级，取决于并行内核与原生梯度验证；不是承诺排期。M1/M2 可以先将 C++ 作为独立库开发；M3 接口冻结后，M4a/M4b 可在相同传播原语上独立推进。

每个 PR 的 DoD：通过单元与集成测试、增加相应失败/边界 fixture、无新增 sanitizer 错误、公开 API 有文档、性能相关变更附 benchmark、语义变化记录 ADR。发布必须通过所属版本的实际验收。

### 13.1 v0.0.2 发布验收

v0.0.2 的功能范围为 M0–M8，以 `develop@2ba1995` 为范围基准。确定发布截点后，
`release/v0.0.2` 只接收稳定化、打包和发布文档。M9 起的功能在独立 feature
分支推进。最终候选以实际发布提交重跑并归档，检查结果逐项记录。

| ID | 必须通过的条件 |
|---|---|
| R02-01 | 发布说明覆盖 M4–M8，版本、tag、README 能力和安装条件一致；关闭已承诺范围内的数值、API 和资源缺陷 |
| R02-02 | 最终源码修订通过 T01–T44 回归、Linux/macOS quality 与 Linux ASan/UBSan，记录提交、环境和 skip 原因；并发变更按 §10.1 验证 TSan |
| R02-03 | 六个正式 wheel 全部由同一个 sdist 构建和 repair，干净环境安装实际产物，验证插件、版本、许可、前向及原生梯度，含 M7/M8 冒烟 |
| R02-04 | 三个 S3 原生可行性 job 全部通过并保留日志；调整阻塞策略须有独立 ADR 和工作流修订 |
| R02-05 | 正式 manylinux x86_64 cp312 与 macOS arm64 cp313 各跑完整 pytest，从 checkout 之外执行并核对导入来源；至少一个正式 wheel 环境完整覆盖 Autograd、Torch、非 JIT JAX，记录依赖及跳过原因 |
| R02-06 | 候选只有 1 个 sdist、6 个 wheel、BUILD-INFO 和 SHA256SUMS。下载后复核 SHA-256、wheel 外部/内部标签、元数据与许可，并留存完整 Git SHA、run ID、sdist digest 和 artifact ID |
| R02-07 | 保留历史 M5 基准及方法，最终候选运行 Release 冒烟和代表性的 noisy expectation/gradient、probs 和 variance 用例，归档原始样本、误差及资源数据 |
| R02-08 | 核对最终 main/tag 的提交与 BUILD-INFO 一致，归档正式候选、发布说明、已知限制、许可及验证记录，获得发布授权后发布 |

在 [wheel 检查脚本](../scripts/check-wheel.py) 增加代表性用例。
M7 验证 `X; AmplitudeDamping(0.25); expval(Z) = -0.5`，以及内点固定噪声下
旋转梯度。M8 验证 `RY(θ)` 的概率及解析一阶导数和返回形状，并验证无门电路的
`var(1e8 Z + X) = 1` 及方差梯度拒绝。候选完整性沿用
[候选校验脚本](../scripts/check-release-candidate.py)。
PyPI 发布、更多正式平台和 M9 新功能均为独立工作。

### 13.2 M9 固定概率单线通道

M9a 增加 PennyLane `BitFlip`、`PhaseFlip`，M9b 增加 `PhaseDamping`。
实现前核对固定 PennyLane 版本的参数和 Kraus 定义；通道只接受有限实标量
p∈[0,1]，沿用 M7 的禁止概率广播、训练概率和 Rewind 求导的规则。Exact/Local
只对旋转参数求一阶导数。所有通道保持 I，并保留其他 wire 的因子。

| 通道 | X 缩放 | Y 缩放 | Z 缩放 | Z→I 系数 |
|---|---|---|---|---|
| DepolarizingChannel | 1−4p/3 | 1−4p/3 | 1−4p/3 | 0 |
| AmplitudeDamping | √(1−p) | √(1−p) | 1−p | p |
| BitFlip | 1 | 1−2p | 1−2p | 0 |
| PhaseFlip | 1−2p | 1−2p | 1 | 0 |
| PhaseDamping | √(1−p) | √(1−p) | 1 | 0 |

内部使用三个独立对角缩放和 Z→I 的有界稀疏表示。Forward AD 对 tangent
应用相同映射，Cached Reverse 按相同分支权重进行转置累加。零系数映射分支
不进入候选，零 primal 的结构支持仍按梯度规则保留。每个通道保留独立
Apply → Merge → Truncate 步骤，并沿用候选、梯度词条和 PMR 硬上限。
若扩展 §6.3 的期望误差界，须先记录固定 CPTP 映射对 Hermitian 算符范数
不增的论证与验证；梯度误差仍独立评估。

M9a 需通过两个通道对应的 T45–T49、旧通道及 M8 回归，含真实 noisy QNode、
双侧非零的 Local 固定掩码梯度、混合测量、跨 limb 和预算重试。M9b 补齐
PhaseDamping 并跑完整矩阵。Linux/macOS 的 CI、macOS 与 WSL2 本地验证和
更新后的支持表、README、ADR 均须齐备，方可关闭 M9。

### 13.3 M10 Cached Reverse checkpoint/recompute

M10a 先测 full trace 的深度、支持集、时间及峰值 PMR 曲线，确认保存中间
trace 是主要可控成本后再进入 M10b。M10b 先在 ADR 预登记无噪 Exact 和
含噪 Local 的代表性负载及收益门槛。初始建议为每类至少一个预登记负载的
PMR 峰值降低至少 25%，稳态中位耗时至多为 full trace 的 2.5 倍。这些阈值
须结合 profiling 确认。未达到收益门槛时保留 full trace。

如立项，默认仍为 full trace，正整数间隔显式开启分段 checkpoint。段边界
保存 primal 和结构支持，反向逐段重建 trace 并释放。重放必须复用相同的
精度、门顺序、归约、结构支持和 Local 掩码；每个测量独立重放，VJP 保持
测量序和并行窗口，JVP 仍使用 Forward AD。逻辑 Tracker 不重复计入 replay，
重算步数单独统计。存活的 checkpoint、段内 trace 和工作缓冲须纳入适用的
词条上限和实时 PMR 预算。预算失败显式报错，并通过 T50–T54 验证清理及重试。

### 13.4 M11 固定双线稀疏 PTM

M11 以纠缠层后的相关故障为目标，测量 Bell 电路中的单线 Z 边缘、
ZZ 奇偶、XX 相干项和联合概率。公开操作为
`pennylane_pauliprop.CorrelatedXXFlip(p, wires=[first, second])`。
固定通道作用在两条不同的 wire，Kraus 左因子对应第一条 wire。
按局部顺序 II、IX、IY、IZ、XI 至 ZZ 表示对角 PTM，第二条 wire
变化最快。非零映射沿用旋转梯度、门级截断、资源限制及 checkpoint
重放。通道参数为固定概率，Approximate Rewind 拒绝该通道。
用例及 T55–T58 验收方案见 [M11 ADR](adr/2026-12-12_m11-correlated-xx-noise.md)。

### 13.5 v0.0.4 与 PyPI Trusted Publishing

PyPI 发布使用 GitHub Actions OIDC Trusted Publishing，不保存长期 PyPI API Token。项目的首次索引发布目标为 v0.0.4，覆盖 M0–M9 和 T01–T49：tag 必须是 `v<pyproject.toml version>`，并指向已合入 `main` 且包含本工作流的提交。保留历史标签 v0.0.2 和 v0.0.3。v0.0.3 因候选产物回读失败而跳过索引上传。

tag 工作流从同一 sdist 构建并验证正式 wheel，每次构建归档一个带尝试编号的 `pauliprop-release-candidate-<attempt>`。
独立验证 job 按上传返回的产物 ID 回读并核对清单摘要及文件。TestPyPI、PyPI 和 GitHub Release 均从此候选产物发布；上传前复核 `SHA256SUMS`，PyPI 目录只包含 wheel 与 sdist。顺序为质量门禁和候选验证、TestPyPI、人工检查及正式 PyPI Environment 审批、正式 PyPI、GitHub Release。两个发布环境只允许 `v*` tag；PyPI Environment 要求 reviewer。

| ID | 验收条件 |
|---|---|
| P01 | Trusted Publisher 与 workflow/environment 身份完全匹配；workflow 仅用 OIDC，不读取或保存 PyPI API Token |
| P02 | tag 和 `pyproject.toml` 版本一致；质量门禁、六个正式 wheel 的隔离安装回归、候选完整性检查均通过后才能进入 TestPyPI |
| P03 | TestPyPI 收到同一候选的六个 wheel 和一个 sdist；人工确认索引文件并按隔离安装步骤验证后，才批准 `pypi` Environment |
| P04 | PyPI 仅由受保护的 `pypi` Environment 上传同一候选的六个 wheel 和一个 sdist |
| P05 | GitHub Release 仅在 PyPI 发布成功后创建，资产与发布候选逐字节一致；发布后核对索引文件及候选 SHA-256 |
| P06 | PyPI 首发完成后，双语 README 才公开 `pip`/`uv` 安装命令及 wheel 支持范围 |

### 13.6 M11.5 近期训练优化

依赖 M4/M5/M10/M11，独立发布线不受影响。保持 FP64 和 Apply → Merge → Truncate，不得隐式近似或提高预算。

| 阶段 | 任务 | 可交付物 |
|---|---|---|
| M11.5-0 | 冻结真实 workload，逐门/逐测量 profiling，建立 M11 baseline | 原始数据、线路与测量定义、归因和预登记性能门槛 |
| M11.5a | Product-state overlap，先完成单样本 Exact 前向与导数 | 编码不进入 Pauli 展开；独立 oracle 及旧路径对照 |
| M11.5b | Shared Batch Forward，流式或分块收缩 | B×M 输出，传播次数不随 B 增长 |
| M11.5c | Shared Batch VJP 与 checkpoint 集成 | 共享参数梯度，trace/reverse 次数不随 B 增长 |
| M11.5d | 真实训练、资源和双平台回归 | loss、梯度、优化器更新及性能验收记录 |

本阶段不承诺 FP32、分片存储、GPU、任意 PTM 扩展、任意纠缠初态、数据重上传、输入编码梯度、跨优化器 step 的持久化 trace cache、自动 checkpoint 规划、Shared LocalTruncated / Rewind，也不承诺跨不同 observable 的联合传播。普通概率/方差接口保持既有支持；新 shared 训练入口优先覆盖真实任务所需的固定实系数 Pauli expectation。概率等其他输出仅在明确需求、独立验收及 ADR 确认后纳入；方差梯度仍拒绝。

### 13.7 M12 [原生输入 VJP](adr/2026-12-13_m12-native-input-vjp.md)

| 阶段 | 任务 | 可测交付物 |
|---|---|---|
| M12-0 | 冻结 v0.0.6/实际旧路径及真实 workload；核对 M11.5 整改 | 版本与来源记录、旧 Shift 实现、配对采样、数值策略及预登记门槛 |
| M12a | 局部导数、稳健乘积扫描、input-only 收缩 | T66–T67；无 shift、无 Cached Reverse trace |
| M12b | Joint Input & Weight VJP，复用终端 primal/support | T68–T69；单次 initial sweep/observable，checkpoint 兼容 |
| M12c | 可选 Torch 桥接，显式参数映射及链式求导 | T70；真实经典编码器与量子权重均可更新 |
| M12d | 原始 broadcast tape 的共享识别 PoC | T71；通过资格及 shape 验证后才允许实施，不阻塞 M12a–c |
| M12e | 真实 Butterfly 训练及回归、双平台与 wheel | T72–T73；冻结样本、完整训练对照及归档 |

- 合并候选必须通过已立项的 T66–T70 与 T73、原有支持范围回归，以及 §7 数值问题处理；真实训练 T72 是完整 M12 关闭的必要条件。若允许早期实现切片合入 develop，必须明确未完成的里程碑/实验接口，不能宣布完整 M12 或端到端性能已验收。
- T71 条件立项，不阻塞显式接口。若立项而失败，撤回该 fast path 或记录延期决策，保持普通广播正确性。
- macOS 和 WSL2 开发证据、GitHub 托管 CI 门禁、正式 wheel 及 Windows 原生可行性按现行 SDS 分工。Torch 为可选依赖，至少在真实集成环境完整跑 Torch 测试；缺失可选依赖的 skip 不能作为该能力通过的证据。
- 发布线与开发线分离，更新双语 README、支持表与 wheel smoke；不在本 ADR 指定 tag、PyPI 上传或提前声明支持。

### 13.8 M13 [共享计算上下文与结构化传播预研](adr/2026-12-14_m13-shared-execution-reuse.md)

1. M13-0 必做。确认 M12 整改与 CI、冻结真实 32Q 输入和产物，完成 T74。
   记录实施或停止的依据。真实证据不支持复用时可凭完整验证与决策结束 M13。
2. M13a 条件启用。对比无缓存、仅终端消融、完整 trace 和 checkpoint。
   先做最小数值 PoC，通过 T75–T77 后才可交付。仅终端方案不扩展公共 API。
3. M13b 依赖 M13a。仅在满足 §8.8 和框架回归时提供显式 Torch 复用。
4. M13-R 独立限时研究，可单独停止。正式交付要求已启用回归、文档与 API 一致、
   远端检查及 wheel 通过，无新增阻塞问题。旧性能目标的变更需单独批准。

## 14. 风险、待决问题与 PoC

| 风险 | 影响 | 缓解与决策门槛 |
|---|---|---|
| R1：Rewind 支持集漏梯度 | 高 | T21/T22；默认 Cached Reverse，Rewind 明确近似 |
| R2：结构 support 指数增长 | 高 | resource budgets；JVP/局部截断；后续 checkpointing |
| R3：Julia 与 C++ 截断顺序或零系数处理不同 | 高 | 固定逐门 fixture；记录 intentional divergence |
| R4：PennyLane 版本/API 变动 | 高 | 锁定版本；真实 QNode 测试；升级独立 PR |
| R5：多线程归约影响阈值决策 | 高 | 固定归约顺序、临界测试、记录误差；不承诺跨硬件 bitwise |
| R6：向量排序和多 limb 反而较慢 | 中 | hash/vector/编码三方 microbench；不预设胜者 |
| R7：近似下 Hamiltonian/多测量合并改变函数 | 高 | 精确模式才启用 VJP 合并优化 |
| R8：直接移植许可与来源 | 中 | M0 检查 LICENSE、NOTICE、贡献源；保留修改声明 |
| R9：wheel 与 OpenMP runtime 兼容 | 中 | clean environment CI；可选 OpenMP；逐平台验证 |
| R10：窗口内 trace 变为保留全部 M 个测量 | 高 | 实测跨阶段峰值与多图 RSS，超预算拒绝 |
| R11：快照失效或 retain_graph 重复消费 | 高 | 独立所有权、版本保护与显式重算策略，未验证不启用 Torch 复用 |
| R12：误判因子独立性或秩快速增长 | 高 | 逐门验证分区，安全限额内精确展开或停止研究 |

PoC 与正式验收按以下里程碑执行；不要求在 M0/M1 提前实现传播、Device 执行或微分层：

| 内容 | 必须完成时间 | 验收与范围 |
|---|---|---|
| C++ 1–2 wire algebra、16 个基础乘积及多 limb 独立 oracle | M1 | T01–T06；相位和存储契约冻结 |
| 固定 Julia v0.9.2、环境锁与 fixture 导出工具、来源和许可记录 | M0/M1 退出前 | 基础代数及小电路 baseline；fixture 字段明确 wire 映射 |
| RX/RY/RZ、CNOT、逐门系数与截断 mask、期望值 fixture 对照 | M2 | T07–T15；逐步扩充 baseline，不作为 M1 的生产实现要求 |
| nanobind + Device 注册及 qml.device 发现 | M0/M1 | 仅脚手架；execute 可显式报未实现 |
| 完整 qml.expval/QNode 与 parameter-shift/finite-diff | M3 | T16–T20；真实电路执行 |
| Forward AD、Cached Reverse 与 RX(0) 零 primal/非零导数 fixture | M4a | T21–T25、T29–T31；与解析值、PennyLane、有限差分核对 |
| Rewind 及近似梯度诊断 | M4b | T26–T28；固定 Julia 源码对照 |

可以在更早阶段做独立、限时的可行性实验；实验结果只用于风险判断，须记录于调研文档，不代替对应里程碑验收。Julia 导出工具随 M2/M4 增补逐门截断和梯度字段；当前 fixture 的实际覆盖范围及未验证项必须明确标记。

FP32 或混合精度由拆分系数、容器及 trace 的内存 profiling 驱动，须通过独立
精度 ADR 约束累加精度、掩码变化及误差。分片存储须先证明归并是主要瓶颈，
并定义固定归并顺序与共享资源预算。通用 PTM/Kraus、可训练噪声与 GPU
需要独立的应用、数值和资源论证。

开放研究议题：Rewind 精确 support 的充分条件、梯度感知截断、逆向 reconstruction error 的估计、checkpoint 策略、共享 observable 传播、CPU/GPU 多字编码。均不应阻塞 MVP；实验功能必须单独标识。

主要风险：实际耗时仍由共享后缀 Pauli 项数/weight trace 主导；输入收缩优化未必达到完整训练目标；高动态范围归约和乘积极值；自动广播参数来源丢失；Torch state/lifetime/经典链式映射；测量 worker 的新增 `[B,N]` 缓冲及 PMR 峰值。通过 M12-0 profiling、独立 oracle、显式 API 优先、受控有序归约及阶段门禁控制风险。若后缀传播主导，应据新证据决定下一优化，不在本里程碑顺便实现 FP32、分片或 GPU。

### M13-R 研究边界

建议最多两个开发日。仅独立研究脚本，先记录真实逐门分区、跨区操作、归并前后项数、
秩、大小、有效测量与连续区间。仅当算符严格分区不相交且输入在该分区为乘积态时，
才逐样本乘期望并按无除法乘积法则累加共享参数贡献。禁止相乘 batch 均值。
用独立子线路和张量积测量作正例，以跨区 CNOT、旋转、CorrelatedXXFlip、重叠、
相消及零因子作反例，对照 dense 和 flat Exact 的 values/dx/dw。Clifford 置换不保证独立。

真实 32Q 预登记代表路径覆盖有意义的测量和时间比例，且量子层加速 ≥2 倍或
PMR 减少 ≥50% 且耗时 ≤基线 1.25 倍时，方可另提生产 ADR。报告展开次数和 RSS。
无真实门表仅记录合成 oracle。立即展开、秩膨胀、覆盖不足或成本抵消即停止。
不改变 Device、PauliSum 或默认模型，不引入有损截断、LocalTruncated/Rewind 复用、
通用广播、纠缠输入、数据重上传、FP32、GPU、分片或跨优化步骤缓存。

## 附录 A：一手参考资料

- [S1] PauliPropagation.jl [官方文档](https://sparqlesim.github.io/PauliPropagation.jl/stable/)；[Release 列表](https://github.com/SparqleSim/PauliPropagation.jl/releases)；[v0.9.2 固定标签](https://github.com/SparqleSim/PauliPropagation.jl/tree/v0.9.2)。
- [S2] [Pauli Data Types](https://sparqlesim.github.io/PauliPropagation.jl/stable/api/PauliDataTypes/) 与 [Primitives](https://sparqlesim.github.io/PauliPropagation.jl/stable/api/Primitives/)。
- [S3] [Propagation](https://sparqlesim.github.io/PauliPropagation.jl/stable/api/Propagation/)、[Truncations](https://sparqlesim.github.io/PauliPropagation.jl/stable/api/Truncations/)、[Advanced Performance](https://sparqlesim.github.io/PauliPropagation.jl/stable/examples/advanced_performance/)。
- [S4] [Gradients API](https://sparqlesim.github.io/PauliPropagation.jl/stable/api/Gradients/)、[Automatic Differentiation Example](https://sparqlesim.github.io/PauliPropagation.jl/stable/examples/8-automatic-differentiation/)。
- [S5] Lin et al., [Backpropagating Pauli Propagation, arXiv:2607.15184](https://arxiv.org/abs/2607.15184)；[HTML v1](https://arxiv.org/html/2607.15184v1)。
- [S6] PennyLane 0.45.1 [Device API](https://docs.pennylane.ai/en/stable/code/api/pennylane.devices.Device.html)。
- [S7] [Building a plugin](https://docs.pennylane.ai/en/stable/development/plugins.html)。
- [S8] [Device API source](https://docs.pennylane.ai/en/stable/_modules/pennylane/devices/device_api.html)、[ExecutionConfig](https://docs.pennylane.ai/en/stable/code/api/pennylane.devices.ExecutionConfig.html)。
- [S9] [Development guide](https://docs.pennylane.ai/en/stable/development/guide.html)、[qml.execute](https://docs.pennylane.ai/en/stable/code/api/pennylane.execute.html)。

资料核对日期：2026-12-01。stable 链接可能随版本更新，实际开发应锁定具体 tag/commit 和依赖 lock。本文未实际运行 Julia/PennyLane/C++ 代码，未逐行审计全部上游源码；尤其是 exact Rewind、实际 Python result shape 的边界情况、具体编译器/Python 平台矩阵、OpenMP wheel 和性能数据，仍需通过上述 PoC 与 CI 确认。
