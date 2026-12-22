# ADR：SQF32 v3 P1a 失败复现、契约缺陷与跨仓修复计划

2026-12-22，计划状态，未实现。本 ADR 只登记复现证据、决策与检验方法；实现、commit、push、merge 仍分别授权。本轮只新增本文件，未改动任何源码、测试或已发布产物。

## 1. 背景与证据等级

### 1.1 复现环境（逐项核对，与证据包一致）

在 WSL2 开发机 `/home/dosh/venvs/tensor4mm/bin/python` + `PYTHONPATH=/home/dosh/repo/q4multi/.deps`、affinity `[0]`、线程 1/1、`CUDA_VISIBLE_DEVICES=""` 下复现。

| 项 | 证据包记录 | 本次实测 |
|---|---|---|
| python | `/usr/bin/python3.12`，`665275d9…` | 一致 |
| torch / numpy / pennylane | 2.6.0+cu124 / 2.5.1 / 0.45.1 | 一致 |
| pauliprop | 0.0.7，模块 `f1089ba6…`，`_core…so` `800a4561…`（661,200 B） | 一致 |
| worker / reference | `4dec8922…` / `ab91b174…` | 一致 |
| 电路转写 | — | 与 `make_qnode` 的 tape 逐门一致（36 / 72 / 108 门，24 读出） |

复现只读引用签批包，未运行签批 orchestrator/worker，未使用真实数据，未训练。产物在开发机 `/home/dosh/repo/sqf32_repro_20261222/`。

### 1.2 复现结果

按 worker 原样构造 3 个 QNode（`interface="torch"`、`diff_method="device"`、`device_vjp=True`）执行 B=1 前向+VJP：

- 异常 `RuntimeError: Propagation exceeded max_terms before expansion`，耗时 108.7 s，VmHWM 1,917,943,808 B（原运行 119.6 s / 1,925,939,200 B）。
- 异常类型为 `builtins.RuntimeError`；`hasattr(pennylane_pauliprop, "ResourceLimitError")` 为 False。
- 失败时设备 tracker history 为 0 条，`peak_terms`、`peak_workspace_bytes` 全部丢失，对应证据包「native 峰值未返回」。

### 1.3 归因数据

| prefix | 门数 | 12M 限额 | 备注 |
|---|---|---|---|
| 0 | 36 | 通过，0.055 s | peak_terms ≤ 2,777（Y）/ 372（Z）/ 66（X），工作区 327 KB |
| 1 | 72 | 失败，105.3 s，RSS 1.91 GB | 实际运行的失败点 |
| 2 | 108 | 失败，76.0 s，RSS 2.01 GB | 增长更快，更早撞限 |

prefix 1 逐 observable（限额降到 2M 以便排序）：8 个 X 全部通过（peak_terms 416,870，工作区 43–46 MB，约 0.8 s）；8 个 Z 与 8 个 Y 全部撞限（4–7 s）。

抬高限额（`max_terms=30,000,000`、工作区 6 GiB）后的真实需求：

| 目标 | 结果 | peak_terms（保留） | generated | 工作区峰值 | RSS | 耗时 |
|---|---|---|---|---|---|---|
| prefix 1 / Z24 | 完成 | 2,010,484 | 7,801,054 | 210.7 MB | 812 MB | 6.2 s |
| prefix 1 / Y24 | 完成 | 20,122,884 | 72,422,811 | 2.10 GB | 3.12 GB | 79.5 s |
| prefix 2 / Y24 | 仍失败（候选数 > 30M） | — | — | — | 4.81 GB | 187 s |

截断探针（prefix 1，仅资源口径，误差口径见 §1.4）：`min_abs_coeff=1e-6` → 0.7–1.0 MB / 0.03–0.05 s；`1e-4` → 56–60 KB / 0.004 s；`max_weight=8` → 11–23 MB / 0.4–1.2 s；`max_weight=12` → 113–483 MB / 4.3–28.9 s。

### 1.4 两个与资源无关的契约缺陷

**D1 — worker 读出错误。** `worker/p1a_qualification_worker.py:65` 的返回表达式写作 `qml.expval(qml.PauliZ(24+j))`，`j` 是函数内泄漏的循环变量（第二个 mixer 循环结束后 `j=7`）。用 worker 自身 QNode 导出的测量对象为 `PauliZ[31]` × 8、`PauliX[24..31]` × 8、`PauliY[24..31]` × 8，即 8 个 Z 读出重复测量同一根线。ADR-2026-12-22 §P0.4 要求「Read X, Y and Z expectations on all eight latent wires」。

**D2 — 冻结参考实现错误。** `reference/reference_qmem_vjp.py:140-154` 的 `write_kraus` 在耦合角全零时（cell 幺正已验证 `||V−I||=0`）仍返回非平凡 Kraus：

- `k[o,a,b] = psi[a]·δ_{b,o}`：数据态落到 latent-out 轴，数据输出指标变成 latent-in 投影；
- `Σ_o K_o K_o† ≠ I`，通道不保迹；
- core=0 时 `⟨X_0⟩ = sin(0.3) = 0.29552020666133955`，等价于把数据角直接旋到 latent 寄存器。

16 线缩减电路（8 数据 + 8 latent，default.qubit）三方对照：

| 对照 | 最大绝对差 |
|---|---|
| PauliProp vs default.qubit | 2.75e-14 |
| 「数据线 RY」语义 vs 冻结参考 | 0.152 |
| 「latent 线 RY」语义 vs 冻结参考 | 8.3e-16（四种 core 配置全部吻合） |

生产侧 `q4multi/latent_density_reference_v2.py:237` 使用 `einsum("opqr,bq->bopr")`，其 `_validate` 要求 latent 角度为 0；`q4multi/circuit_spec_v2.py:248-281` 的写门序列与 worker 完全一致。意图语义是「数据线 RY」，冻结参考与自身 docstring、ADR 与生产规范均矛盾。

**后果。** worker 自身 QNode 在 prefix 0 与冻结参考逐分量比对，`within_tol = 0/24`，最大差 0.152（门限 `1e-8 + 1e-6·|ref|`）。即使资源充足，P1a 也会在第一个 `tolerance()` 检查失败。

### 1.5 库侧契约缺口

`docs/SDS.md:677` 已要求错误分类 `InvalidCircuit / UnsupportedOperation / UnsupportedMeasurement / UnsupportedGradient / ResourceLimitExceeded / NumericalError`、在 bindings 映射为明确 Python 异常、公开消息含 gate/tape index 或资源统计。实现未落地：

- `cpp/bindings.cpp` 无 `register_exception`，`ResourceLimitError`（`cpp/include/pauliprop/storage/workspace.hpp:13`）被默认翻译为 `builtins.RuntimeError`；
- `propagator.hpp:277-280`、`gradient.hpp:118`、`workspace.hpp:34` 的消息不含 gate/tape/measurement index 与资源统计；
- 失败路径丢弃 `PropagationStats`，tracker 无记录。

### 1.6 契约记录口径偏差

`qnode_contract.json` 的 `prefix_gate_lengths [28,56,84]` 只计每窗口 28 个数据块门；实际门数为 36 / 72 / 108（每窗口另有 8 个 latent mixer 门）。

## 2. 决策

| Track | 范围 | 内容 | 授权 |
|---|---|---|---|
| A | pennylane-pauliprop | 实现 SDS §9 资源错误契约（类型化异常 + 结构化消息） | 库内开发；发布另需授权 |
| B | q4multi 隔离副本 | 分类器按类型优先 + 文本兜底；诊断保持零执行 | 离线隔离；不动签批包 |
| C | q4multi + 预算 | 可行性重设计：抬限额 / 截断 / 合并相同 observable | 新授权 |
| E | q4multi | 修冻结参考（或改用生产 v2 参考）并建立正确 oracle 回归 | 离线隔离 |
| F | q4multi | 修 worker 读出 Z 分支 | 离线隔离 |
| D | 两仓 | 隔离目录、独立 SHA 清单、证据只读、禁真实数据/训练 | 持续 |

结论更新：修好分类器只能让诊断阶段运行，**不会**产生通过结果；数值比对会在 prefix 0 先失败。审计的 STOPPED 结论不变，失败原因集合增加 D1、D2 两项。

## 3. 各轨道改动

### 3.1 Track A — pauliprop 资源错误契约

改动点：

- `cpp/bindings.cpp`（`NB_MODULE`）：注册 `pauliprop::ResourceLimitError` 为 `pennylane_pauliprop.ResourceLimitError`，基类 `RuntimeError`，并在 `python/pennylane_pauliprop/__init__.py` 导出。
- `propagator.hpp` 三个 `check_term_limit` 调用点（`canonical_observable`、`apply_and_merge`、sorted 分支）：补 gate index（反向位置与原电路索引）、`candidates`、`limit`、`current_terms`、`peak_terms`、`generated_terms`。
- `gradient.hpp:118` `check_budget`：补 step index、`count`、`limit`、`cached`。
- `workspace.hpp:34` `do_allocate`：补 `requested`、`live`、`limit`。
- `bindings.cpp` 的 `execute_forward` / `differentiate_native` / `shared_native` 测量循环：捕获后补 `measurement_index`、`tape_index`、`peak_workspace_bytes` 再重抛。

消息格式保持原前缀并追加字段，例如：

```text
Propagation exceeded max_terms before expansion: candidates=12000001 limit=12000000
gate_index=83 gates=84 measurement_index=3 current_terms=8119042 peak_terms=8119042
peak_workspace_bytes=2013166592
```

约束：只含 gate/tape index 与资源统计，不含用户数据（SDS §9）；`max_terms` 仍是候选数上限而非内存上限（SDS §6.3、M2 ADR），文档须保持该口径；数值路径、`PropagationStats` 语义、tracker 失败时不留记录的约定保持原样。

文档同步：新增 `docs/adr/2026-12-22_resource-error-contract.md`（决策与备选），更新 `docs/SDS.md` §9（Python 类型名、字段清单、映射表），`CONTEXT.md` 增加验收条目（建议新开 T78「资源错误分类与 bindings 显式异常映射」，交叉引用 T12/T31）。

### 3.2 Track B — q4multi 分类器（隔离副本）

权威包 `/Users/lhuna/repo/q4multi/.sqf32_v3_p1a_signed_runtime/` 保持原样：`admit()` 钉 worker `4dec8922…`，改动会触发 `artifact_hash_mismatch`；重签需新授权。修复只在新建隔离目录的副本中进行。

```python
RESOURCE_TOKENS = ("propagation exceeded max_terms",
                   "differentiation exceeded max_gradient_terms",
                   "execution exceeded max_workspace_bytes",
                   "observable exceeded max_input_contributions",
                   "out of memory", "outofmemory", "resourcelimit")

def classify(e):
    if isinstance(e, MemoryError):
        return "resource_exhaustion"
    try:
        import pennylane_pauliprop as pp
        if isinstance(e, getattr(pp, "ResourceLimitError", ())):
            return "resource_exhaustion"
    except Exception:
        pass
    text = (type(e).__name__ + ":" + str(e)).lower()
    return "resource_exhaustion" if any(t in text for t in RESOURCE_TOKENS) else "engineering"
```

约束：类名必须留在 `runtime/p1a_watchdog.py:35` 的四类白名单内（`quantum_feasibility` / `resource_exhaustion` / `data_integrity` / `engineering`），新类名会变成 `invalid_failure_event`；`failure_code` 保持 `NATIVE_OR_RUNTIME_EXCEPTION`、worker 仍返回 2；`Fail` 显式路径不动。orchestrator 的 `diagnostic_eligible()`（`runtime/p1a_guard_orchestrator.py:127-131`）已含 `resource_exhaustion`，无需改动。诊断步骤（worker:240-249）保持零执行，只把失败详情与解析字段写入报告；步骤名 `diagnostic_single_safe_b1_forward_prefix_t0` 与实现不符，在隔离副本中改名或加注并同步其静态测试。

### 3.3 Track C — 可行性重设计（替换原方案）

实测否掉的两条路径：

- `product_prefix`：`cpp/bindings.cpp:139-151` 的 `prepare_prefix` 只接受单线 `Hadamard`/`RY`，本电路第 3 个门即 `IsingZZ`，最多只能折叠 2 个门。
- shared 路径：`python/pennylane_pauliprop/device.py:725-731` 要求 exact + hash + 无 `product_prefix`，且角度批次为 `[B, wires]` 的初始乘积态；本电路编码角在 3 个深度交错、每样本不同，与固定后缀模型不兼容。

保留的杠杆（按契约兼容性排序）：

1. 抬限额：prefix 1 精确可行（30M 候选、工作区 ≥ 2.5 GiB、RSS 约 3.1 GB、24 读出约 12 分钟/样本）；prefix 2 在 30M 仍失败。
2. 截断：`min_abs_coeff` / `max_weight` + `gradient_semantics="local_truncated"`，语义从 exact 变为近似，只能作为独立命名的新契约重新资格化。
3. 合并相同 observable：修好 D1 后仍可合并重复读出的传播（本轮 8 个 Z 完全相同）。
4. 减少读出或深度：改 raw72 特征契约，属重设计。

### 3.4 Track E — 修冻结参考

以生产 v2 参考 `q4multi/latent_density_reference_v2.py` 的收缩式为准修复 `reference/reference_qmem_vjp.py:148`，或直接改用 v2 参考。修复后须同时满足 §5.3 的四类回归。

### 3.5 Track F — 修 worker 读出

`worker/p1a_qualification_worker.py:65` 的 Z 分支改为 `qml.expval(qml.PauliZ(24+q))`，并同步更新隔离副本的静态文本断言（`tests/test_actual_worker_static.py:15` 断言 `max_gradient_terms=12000000`、`diff_method="device",device_vjp=True` 等字面量）。

### 3.6 Track D — 流程与审计

新增产物全部放隔离目录并写独立 SHA256 清单；原证据、签批包、`result.json` / `p1a_failure_record.json` / guard 日志保持原样；不 commit 数据、权重、预测或 `artifacts/`；P1b–P3 保持封存；任何新运行需新 release ID、新签名与新授权。

## 4. 备选方案与取舍

| 方案 | 结论 | 理由 |
|---|---|---|
| 仅 enrich 异常消息 | 不采纳 | SDS §9 同时要求明确 Python 异常类型；harness 仍需字符串匹配 |
| 类型化异常 + 结构化消息 | 采纳 | 满足 SDS §9，兼容既有 `pytest.raises(RuntimeError, match=…)` 与 C++ `REQUIRE_THROWS_AS` |
| 异常对象挂结构化属性 | 备选 | 需自定义 translator；消息已足够支撑分类与诊断 |
| 新增失败类名 | 不采纳 | watchdog 白名单只有四类，新类名会变成 guard violation |
| 改签批包内 worker | 不采纳 | 断签名链，重签需新授权 |
| 抬 `max_terms` 到 12M 以上即可通过 | 部分成立 | prefix 1 可行，prefix 2 在 30M 仍失败；且须同时抬工作区 |
| 截断救援 | 不采纳为救援 | 语义改变；q4multi 规则要求 32Q 上限失败是有效记录结果，不得静默近似 |
| shared / `product_prefix` 折叠编码 | 不适用 | 见 §3.3 实测理由 |

## 5. 检验方法

### 5.1 Track A（pauliprop）

先写失败测试再实现（TDD）：

1. C++：`cpp/tests/test_propagation.cpp`、`cpp/tests/test_gradient.cpp` 新增带 `[T12]` / `[T78]` tag 的用例，断言消息含 `gate_index`、`candidates`、`limit`，类型仍为 `ResourceLimitError`。
2. Python：新增 `tests/test_resource_errors.py`，断言 `pytest.raises(pennylane_pauliprop.ResourceLimitError)`、`isinstance(e, RuntimeError)` 成立、三个上限与 `max_input_contributions` 各自含规定字段、消息不含用户数据。
3. 失败不留部分状态：同 Device、同资源重试成功；tracker 失败语义不变；线程 1/2/4/8 异常顺序与内容一致。
4. 既有资源用例回归：`tests/test_m5_runtime.py`、`test_device_forward.py`、`test_device_gradients.py`、`test_device_probabilities.py`、`test_device_noise.py`、`test_device_variance.py`、`test_correlated_noise.py`。

门禁（按 AGENTS 顺序）：

```sh
source scripts/dev-env.sh && ./scripts/check.sh
./scripts/check-core.sh core-test core-test-sanitized core-test-tsan
```

WSL2 对齐：Clang 18、`CMAKE_CXX_SCAN_FOR_MODULES=OFF` 独立 `pip --target` 构建后 `python -m pytest -q`；隔离 wheel 运行 `scripts/check-wheel.py`。数值结果零变化，`ctest` 计数不减少，容差不放宽。

### 5.2 Track B（q4multi）

1. 分类器纯函数回归（扩展现有 4 项至约 10 项）：真实 native 消息 `Propagation exceeded max_terms before expansion`、`Differentiation exceeded max_gradient_terms`、`Execution exceeded max_workspace_bytes`、`MemoryError`、`ResourceLimitError` 类型、非资源 `RuntimeError` 与未知类型仍为 `engineering`、设备参数校验错误 `max_terms`/`max_workspace_bytes`/`max_gradient_terms must be ...` 仍为 `engineering`、类名在白名单内。
2. worker 级（注入假设备）：monkeypatch `qml.device` 使 execute 抛目标异常，断言 `p1a_failure_record.json.failure_class == "resource_exhaustion"`、`failure_code` 不变、worker 返回 2、事件 `class` 在白名单内；禁止真实构造与执行。
3. orchestrator 级（mock guard/worker，沿用 `--event-only-mock` 风格）：正例 `resource_exhaustion` → `diagnostic_attempted=True`、`diagnostic_count=1`、终态 `STOPPED_SINGLE_DIAGNOSTIC_COMPLETE` / 退出码 10 且 consumer 白名单接受；负例 `engineering` → `diagnostic_count==0` + `skipped_not_diagnostic_eligible`。
4. 运行方式：`python -m unittest discover`（该包无 pytest 配置）。
5. 证据完整性：`shasum -a 256` 复核 `result.json eaa58a06…`、`p1a_failure_record d15bd910…`、`qnode_contract f25a1200…`、`environment_identity bf529f54…`、`normal_guard 815089dc…`、`master_guard ae325e2a…`、`archive_guard 356dc9db…`、`p1a_archive ae14504f…`，以及 worker `4dec8922…`、reference `ab91b174…`。

### 5.3 Track E（参考实现）

1. core=0 时通道为恒等：latent 读出 `⟨Z_j⟩ = 1`、`⟨X_j⟩ = ⟨Y_j⟩ = 0`。
2. 保迹：`Σ_o K_o†K_o = I`。
3. 与 16 线 default.qubit 缩减电路逐分量差 ≤ 1e-10（三个 prefix 各自可算的深度）。
4. 与生产 v2 参考逐分量一致。
5. 三个 prefix 的 raw72 与 PauliProp 差 ≤ `1e-8 + 1e-6·|ref|`。

### 5.4 Track F（worker 读出）

1. 断言 24 个测量对象精确为 `PauliZ[24..31]`、`PauliX[24..31]`、`PauliY[24..31]` 各 8 个。
2. 断言 prefix 0 的 raw72 通过 §5.3 的容差。

### 5.5 Track C（可行性）

1. prefix 1 在 `max_terms=30,000,000`、工作区 ≥ 2.5 GiB 下完成 24 读出，记录 peak_terms、peak_workspace_bytes、RSS 与逐 observable 耗时。
2. prefix 2 在同一预算下的结论（完成 / 失败 / RSS 看门狗触发）单独记录，不外推。
3. 截断方案另立契约名，误差对照 §5.3 的正确 oracle，不与 exact 契约混用。

### 5.6 跨仓小规模闭环

```python
dev = qml.device("pauliprop.cpu", wires=3, max_terms=1)
tape = qml.tape.QuantumScript(
    [qml.RY(0.3, 0), qml.CNOT([0, 1]), qml.RY(0.7, 1), qml.CNOT([1, 2])],
    [qml.expval(qml.Z(2))],
)
# 期望 pennylane_pauliprop.ResourceLimitError（RuntimeError 子类），
# 消息含 candidates / limit / gate_index；再送入 harness classify() → resource_exhaustion
```

## 6. 验收门槛与回归基线

| 项 | 基线 |
|---|---|
| prefix 0（36 门） | peak_terms ≤ 2,777，工作区 327 KB，24 读出 0.055 s |
| prefix 1（72 门） | Y 读出 peak_terms 20,122,884、generated 72,422,811、工作区 2.10 GB、RSS 3.12 GB、79.5 s；Z 读出 peak_terms 2,010,484、工作区 210.7 MB、6.2 s；X 读出 peak_terms 416,870、工作区 43–46 MB |
| prefix 2（108 门） | 12M 与 30M 候选均失败（30M 时 RSS 4.81 GB、187 s） |
| 复现签名 | `RuntimeError: Propagation exceeded max_terms before expansion`，约 109 s，RSS 约 1.92 GB |
| 16 线缩减电路 | PauliProp vs default.qubit ≤ 2.75e-14；修复前数据线语义 vs 冻结参考 0.152；修复后的回归见阶段 3 |

## 7. 边界与禁止项

- 签批包与证据只读；不重跑 actual；不进入 P1b–P3；真实数据保持封存。
- 不使用真实特征、test 数据、训练或模型 checkpoint。
- 不静默近似、不缩电路救援、不放宽测试容差。
- 提交内容排除数据、权重、预测与 `artifacts/`；禁止 force push 与改写共享历史。

## 8. 未决问题

1. prefix 2 的完整资源需求仍未测得：本机合成探索在 30M 上限的首个失败读出观测到 43,582,504 个候选，peak terms 29,388,324，未触及 6 GiB 工作区上限；未运行其余 23 个读出，不外推。
2. 冻结参考已修复：`contract_with` 改为收缩数据输入 index `q`，并已通过保迹、core=0、生产 v2 raw/mean 与 VJP 差分回归。
3. 截断相对正确 oracle 的探索误差已记录（`min_abs_coeff=1e-4` 时最大绝对差 `3.0743e-4`，不通过 exact 容差）；作为独立新契约的资格门槛仍待登记，本轮未晋升为 exact 或签批方案。
4. 8 个 Z 读出重复传播是否合并为一次，属实现优化，需评估与 tracker 统计口径的关系。
5. 新资格运行的 release ID、签名与授权流程待定。

## 9. 产物位置

- 开发机复现脚本与原始结果：`/home/dosh/repo/sqf32_repro_20261222/`（`repro.py`、`child_*.json`、`results.jsonl`、`*.log`）。
- 复现未改动签批包：8 个证据文件与 worker、reference 的 SHA256 与原值一致。

## 10. 分阶段实施（2026-12-22）

| 阶段 | 范围 | 交付与出口 | 当前状态 |
|---|---|---|---|
| 1 | Track A：pauliprop 资源错误契约 | 显式 `ResourceLimitError`、四类资源字段与 bindings 位置/峰值、T12/T31/T78 回归、ADR/SDS/CONTEXT 同步 | `f5833ec` + 复审整改 `617b409` + 第二轮复审整改已提交并推送；Device 四限额均类型化，variance Python 预检补齐完整字段集 |
| 2 | Track B：q4multi 隔离分类与零执行诊断 | 类型优先、文本兜底的分类器；worker 注入假设备与 orchestrator mock 回归；白名单与 `failure_code` 不变；诊断步骤保持零执行 | 已在 `.sqf32_v3_p1a_phase2_track_b` 隔离副本提交 `060badd`；28 项回归通过；未触碰签批包 |
| 3 | Track F + Track E：q4multi 隔离数值正确性 | 修复 worker 的 Z 读出；修复冻结参考或改用生产 v2；验证 core=0、保迹、16 线 oracle、v2 一致性与 prefix 0 raw72 | 已完成并测试：24 个读出精确为 `Z/X/Y[24..31]`；参考收缩修正；保迹、core=0、三 window/prefix0 16 线、生产 v2 raw/mean、VJP 差分均通过；第二轮定位 QNode `2.9009e-8` 为 worker 未设 Torch 默认 `float64` 的边界降精度，修复后 QNode 对直接 tape 最大差 `0.0`、对 oracle 约 `1e-15`；详见隔离副本 `docs/PHASE3_TRACK_EF_NOTES.md` |
| 4 | 跨仓小闭环与 Track D 证据审计 | 新异常类型进入隔离 `classify()`；运行白名单、worker/orchestrator 最小闭环；独立 SHA256 清单并复核原证据只读 | 已完成：用 `617b409` 新建 Python 3.12 wheel，真实 `max_terms` 与 Device `max_input_contributions` 错误经 `parse_failure_fields`/`classify()` 为 `resource_exhaustion`；签批包 86 文件哈希保持；详见 `PHASE4_CLOSED_LOOP_AUDIT.md` |
| 5 | Track C：可行性重设计 | 在正确 oracle 下记录抬限额后的 prefix 1 全读出与 prefix 2 同预算结论；截断仅以独立契约评估 | 已完成本机合成探索，未创建新签批 actual：**以下仅为直接 NumPy tape `Device.execute` 路径，不是 Torch QNode harness，也不包含升预算梯度**；prefix1 30M/6GiB 24/24 完成且通过 exact 容差；prefix2 同预算 Y0 在 30M 候选处失败；截断 `min_abs_coeff=1e-4` 单独记录且不通过 exact；详见 `PHASE5_FEASIBILITY_REPORT.md` |

Track D 的隔离目录、独立 SHA256、证据只读、禁真实数据/训练约束贯穿各阶段。阶段 1 只修改 pauliprop 工作区；阶段 2–3 的 q4multi 改动仅进入新建隔离副本，不触碰签批包。隔离副本已加入 q4multi 的 `.gitignore`，外层例行 `git add -A` 不会收入其中的签批证据副本。

**资格状态不变：P1a 本身仍为 STOPPED。**阶段 3–5 的修复、误差对照与升预算可行性数字不创建新 release ID/签名，也不构成重新资格化；本轮后续的仓库集成与 CI 发布工作流仅发布软件提交，不改变签批 actual 状态。
