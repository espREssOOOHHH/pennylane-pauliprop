# ADR：规范设计来源与 PauliSum 契约

- 日期：2026-12-02（Asia/Shanghai）
- 状态：采纳
- 来源：Consolidated Code Review 01–15、24–30
- 设计契约：[SDS §5.2、§13–14](../SDS.md)

## 决定

维护中的设计仅位于 docs/SDS.md；日期调研文档保留研究背景，CONTEXT 记录当前阶段和验证证据。AGENTS 只记录持久开发规范。原日期 SDS 移动而非复制，避免两个权威来源。

两种 PauliSum 的 erase_if 都先 Merge，再过滤唯一非零项；例如 0.006+0.006 在阈值 0.01 时保留，0.006-0.006 不触发 predicate。size 统一为逻辑非零词数，storage_size 单独暴露后端物理占用。首次 add 绑定维度，clear 解除绑定，取消为零和过滤为空不解除绑定。

add 对 NaN/Inf 和 FP64 中间累加溢出抛异常，验证失败保持原值；Sorted 通过查找当前累计值预检，接受此阶段的线性成本。备选为延迟到 canonicalize 才检查，但会使两个后端在相同输入处失败的时机不同。各词保持插入顺序归约，不承诺任意重排后浮点位级一致。

显式 snapshot_terms 返回拥有内容的有序副本；for_each_term 在规范化容器上不复制词，Hash 的顺序不作为契约。Sorted 的排序/归约复用原 vector，快照与原地规范化共享逻辑。备选为每次 terms 都复制，不适合作为后续 kernel 的默认热路径。

## 里程碑解释

M0/M1 完成代数、存储与上游参考环境。传播、完整 QNode 和梯度分别归属 M2、M3、M4。早期可行性实验不等于提前实现生产层，也不等于后续里程碑通过。详见 SDS §14。

## 后果与验证

接口从 terms 改为 snapshot_terms/for_each_term。dirty Sorted 的 add/size 可以有额外扫描或快照成本；M2/M5 benchmark 后再优化，优化必须保留当前差分和边界测试。新增 T05/T06 回归验证 merge/filter、size、维度、有限性、溢出、碰撞和数值归约；T01–T04 使用独立 oracle 与多 limb 边界。真实执行结果记录在 CONTEXT。
