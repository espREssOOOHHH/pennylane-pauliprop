# ADR: M3 Device validation boundaries

- Date: 2026-12-02 (Asia/Shanghai)
- Status: accepted for the current M3 slice
- Contract: [SDS §8](../SDS.md)

## Decision

Validate original tape wires and trainable observable coefficients in `setup_execution_config` before PennyLane gradient expansion, and repeat validation at direct `execute` entry. Inspect actual differentiable parameters instead of treating every default QuantumScript parameter index as trainable: plain fixed coefficients remain usable. Reject native gradient flags and incompatible lossy transform methods at both entry points. Python exposes the core's weight and term-count limits; complete workspace bytes remain unsupported.

Allowlisted lazy adjoints lower by reversing the base decomposition and negating primitive rotations. Global phase is retained as an explicit no-op gate but its numeric parameter must be finite. Bound recursive depth and serialized gate count. A lossy finite-diff test records the same gate-name schedule for forward and perturbation tapes; no algebraic gate simplification is permitted.

## Remaining acceptance work

M3 still needs comprehensive preprocessing/decomposition coverage and broader T16–T20 acceptance. PennyLane 0.45.1 rejects broadcasted-parameter gradients at its gradient transform; M3 supports broadcasted forward execution and records this limitation. Native Jacobian/JVP/VJP remain M4 work. The current C++ bridge still constructs per-measurement results independently.
