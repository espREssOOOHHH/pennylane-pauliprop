# M5 串行传播与测量并行

日期 2026-12-06（Asia/Shanghai）。

Sorted 传播先把原始贡献或展开候选写入预留向量，稳定排序后按贡献顺序累加。系数、维度或累加溢出会让当前 sum 保留原状。成功后交换向量，回收上一轮缓冲。现有逐项插入保持原有异常契约。Hash 保持默认后端，两者继续共享 Apply → Merge → Truncate 语义。Sorted 仅返回 expectation 的路径直接遍历 canonical view，Hash 为固定累加顺序保留有序快照。

PennyLane 的独立前向调用在解析 observable 和 rotation generator 之前按 64/128/256/512 wires 选择词宽。Clifford 的局部映射表由原生成元参考算法生成，热路径只更新门绑定的 1 或 2 个 wires。映射、相位和 spectator wires 由原有密集矩阵对照与跨字长测试覆盖。

同一次 tape 中，工作线程处理互不共享可变状态的测量分区。主线程重新按输入索引汇总结果和诊断；同一批测量出现多个错误时，传播最早索引的错误。nanobind 在执行值类型 C++ 调用期间释放 GIL，返回 Python 容器前重新获取。设备 tracker 属于 Python 侧调用状态，并发调用测试不共享活动 tracker。

Jacobian 和 JVP 支持同样的测量并行。VJP 串行流式归约，避免为多个测量提前保存完整 Jacobian。微分路径沿用 M4 的 Hash 与固定字长，因此用户选择 Sorted 只影响独立前向调用。标准 C++ 线程使并行执行不依赖 OpenMP 运行时。

`max_workspace_bytes` 在完整的传播、分配器、排序临时空间和梯度缓存计量落地前继续显式拒绝。
