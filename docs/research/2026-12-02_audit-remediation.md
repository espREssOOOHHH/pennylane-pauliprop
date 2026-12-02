# M2 audit remediation record

Source: user-provided `PauliProp_Followup_Review_20261202.md`. The report is external review data; design decisions below are recorded against the repository SDS.

- 31: Set HashPauliSum as the temporary propagation default. SortedPauliSum remains available explicitly as a correctness reference. The Release scaling baseline and command are in `benchmarks/README.md`.
- 32: Keep `max_terms` as a logical canonical/pre-merge candidate limit. Add `max_input_contributions` to limit raw initial entries, including duplicates. Check byte multiplication before building the initial sum. Reject `max_workspace_bytes` explicitly until complete workspace accounting is implemented. Neither count option claims a hard memory ceiling; allocator failure remains an exception at the C++ API boundary. Python runtime translation belongs to M3.
- 33: Identity/GlobalPhase skip steps, while serialized zero-angle and all-I rotations run merge/truncate. Preserve trainable zero-angle operations for M4.
- 34: Empty multi-observable calls return empty only after validating circuit/options.
- 35: Fixed `PauliWord<8>` propagation remains M5 performance debt; width dispatch should wrap typed core implementations without per-term type erasure.
- 36: A test-only generated C++ fixture consumes checked-in Julia JSON and checks every reverse step on both backends. `scripts/check.sh` checks generated-data drift.
- 37: Added independent multi-measurement checks, a nonzero discarded expectation example, cross-limb backend comparison and diagnostics. Broader differential seeds remain useful future coverage.
- 38: M2 benchmark exists. T09 default.qubit and T15 Python checks remain M3 acceptance.
- 39: Native sanitizer builds now use non-recovering UBSan. An isolated signed-overflow probe exited nonzero (134) with a runtime diagnostic. No intentional UB was added to tests.

Branch protection remains an administrator task. This work does not change repository settings or merge branches.
