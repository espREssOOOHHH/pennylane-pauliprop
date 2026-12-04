# ADR: M2 resource limits and gate schedule

- Date: 2026-12-02 (Asia/Shanghai)
- Status: accepted
- Contract: [SDS §5.2, §6.3, §8.2.1](../SDS.md)

## Decision

`max_terms` counts canonical nonzero initial words and nonzero pre-merge candidates at each gate. It is not a physical memory ceiling. `max_input_contributions` independently caps raw input entries before building the sum, including duplicate and cancelling terms. The C++ API rejects every `max_workspace_bytes` setting until full simultaneous workspace accounting exists in M5. A checked multiplication detects initial term byte-count overflow, but does not estimate allocator overhead or peak RSS.

Approximate truncation follows the serialized operation schedule. Identity and GlobalPhase have no propagation step; zero-angle and all-identity Pauli rotations still cause a merge/truncate step. Trainable zero-angle rotations remain in the M3 tape because their derivatives may be nonzero.

## Alternatives and consequences

Treating `max_terms` as a hard memory cap would require accounting for current sum, sorted snapshot, candidate sum, sorting, result copy, and allocator overhead. Such a promise would be false in M2. Silently ignoring `max_workspace_bytes` was rejected. The default Hash backend mitigates quadratic insertion; the explicit Sorted backend retains atomic public `add` semantics until a transactional bulk builder is designed.

M3 may change internal buffers and storage selection, but it must preserve observable-level independent propagation, deterministic coefficient reduction, overflow behavior, and the serialized schedule. The M5 backlog covers bulk building, reusable buffers, narrow-word dispatch, full workspace accounting, and expectation-only result paths.
