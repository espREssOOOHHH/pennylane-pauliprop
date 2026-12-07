# M5 串行传播与测量并行

日期 2026-12-06（Asia/Shanghai）。

Sorted 传播先把原始贡献或展开候选写入预留向量，稳定排序后按贡献顺序累加。系数、维度或累加溢出会让当前 sum 保留原状。成功后交换向量，回收上一轮缓冲。现有逐项插入保持原有异常契约。Hash 保持默认后端，两者继续共享 Apply → Merge → Truncate 语义。Sorted 仅返回 expectation 的路径直接遍历 canonical view，Hash 为固定累加顺序保留有序快照。

PennyLane 的独立前向调用在解析 observable 和 rotation generator 之前按 64/128/256/512 wires 选择词宽。Clifford 的局部映射表由原生成元参考算法生成，热路径只更新门绑定的 1 或 2 个 wires。映射、相位和 spectator wires 由原有密集矩阵对照与跨字长测试覆盖。

同一次 tape 中，工作线程处理互不共享可变状态的测量分区。主线程重新按输入索引汇总结果和诊断；同一批测量出现多个错误时，传播最早索引的错误。nanobind 在执行值类型 C++ 调用期间释放 GIL，返回 Python 容器前重新获取。设备 tracker 属于 Python 侧调用状态，并发调用测试不共享活动 tracker。

Jacobian、JVP 和 VJP 使用与前向相同的宽度派发。VJP 按窗口并发计算，按测量顺序归约，最多同时保留一个线程窗口的临时梯度行。Hash 微分保留每次测量的独立截断语义。Cached Reverse 在反扫时释放已经消费的 checkpoint。JVP 与 Rewind 复用快照存储。

`max_workspace_bytes` 使用共享的受限 PMR 分配器，涵盖 Hash 容器、Sorted 排序临时缓冲、梯度 checkpoint、结构 support、并发结果窗口和候选块。每次调用构造的只读 `BasicCircuit`（含 gate IR 与 Clifford wire 向量）按输入电路存储计量，解析后的 observable terms 则计入工作区。限制绑定到每次 native tape，实际并行重叠决定峰值，接近上限时并发分配重叠可影响预算结果，即使 tape 和线程数相同也应留出余量。超限会显式失败，后续 tape 可以继续使用同一 Device。Tracker 保持逐 tape 处理，以保留部分失败时的已完成记录。

前向大单测量在每个候选块至少约 1,024 个输入词时启用前向块并行。候选扁平化保持原词顺序，继续按同样的稳定归并规则累加。普通多 tape 批次按 tape 入队并为每个 native 调用只分配一个线程。
