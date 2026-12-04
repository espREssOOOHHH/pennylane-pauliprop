# PennyLane PauliProp

A C++20 sparse Pauli propagation simulator exposed as the PennyLane device `pauliprop.cpu`. The standalone C++ core implements Pauli algebra and sparse sums, Clifford and PauliRotation propagation, merge-before-truncate policies, propagation diagnostics, and computational-basis expectations. The PennyLane plugin now executes an analytic expectation-value subset through the native core: basic Clifford gates, RX/RY/RZ, initial BasisState, Pauli observables and real Pauli sums. Exact-mode `best`, parameter-shift and finite-diff use PennyLane transforms; native derivatives and broader M3 preprocessing remain under development. Rot, U1/U2/U3, PhaseShift, T, SX, CRX, CRY, CRZ, Toffoli, and CSWAP use bounded decomposition into the native set. PauliRot, MultiRZ, and IsingXX/YY/ZZ each execute as a single native Pauli rotation.

The maintained contract is [docs/SDS.md](docs/SDS.md). See [CONTEXT.md](CONTEXT.md) for acceptance status and revision-specific validation, [AGENTS.md](AGENTS.md) for development rules, and the [four-stage research plan](docs/research/2026-12-01_research-plan.md) for the roadmap.

## Development setup

| Tool | Baseline |
|---|---|
| C++ | C++20; CI uses LLVM 18, local LLVM 23 is additionally checked |
| CMake / Ninja | CMake >=3.25 (preset schema 6), Ninja >=1.11 |
| Catch2 | >=3; local 3.16.1; CI native versions appear in package-manager logs |
| Python | 3.13 in CI; declared range >=3.12,<3.15 |
| uv | 0.11.24 in CI |
| Python dependencies / Ruff | exact resolved versions in uv.lock; use --locked |
| Isolated build dependencies | scikit-build-core 1.1.2, nanobind 3.1.0 pinned in pyproject.toml |
| Platforms | Linux x86_64 and macOS arm64 CI targets; remote results tracked in CONTEXT |

On macOS install Homebrew dependencies, select LLVM, then build the editable package:

```sh
brew bundle install --file Brewfile
source scripts/dev-env.sh
uv sync --locked --group dev
./scripts/check.sh
```

The Brewfile prefers LLVM 18. `dev-env.sh` falls back to an installed unversioned LLVM, and accepts `PAULIPROP_LLVM_PREFIX` for an explicit toolchain. CI fixes the compiler/tooling major and uv version; OS package patch versions can move and are recorded by each run. Linux CI installs clang-18, clang-format-18, clang-tidy-18, CMake, Ninja, Catch2 v3 and ripgrep. OpenMP is optional and off by default.

`check.sh` forces a rebuild and installation of the current native extension before Python tests, then runs Ruff, LLVM clang-format, clang-tidy, C++ tests and pytest. Native smoke tests call actual PauliWord functionality. `uv run --no-sync` prevents a subsequent implicit environment sync from replacing the tested extension.

## Standalone C++ validation

The core needs neither Python nor nanobind. Always configure and build before CTest:

```sh
cmake --preset core-test
cmake --build --preset core-test
ctest --preset core-test

cmake --preset core-test-sanitized
cmake --build --preset core-test-sanitized
ctest --preset core-test-sanitized
```

Or use `./scripts/check-core.sh core-test core-test-sanitized`. Every test preset fails if it discovers no tests. Local and CI sanitizer builds halt on undefined behavior; the CI sanitizer job runs the standalone core independently of the quality matrix.

The Device exposes `min_abs_coeff`, `max_weight`, `max_terms`, `max_input_contributions`, and explicit approximate finite-difference opt-in. Either a positive `min_abs_coeff` or a configured `max_weight` selects the lossy gradient policy: only explicit finite-diff opt-in is allowed. It rejects `max_workspace_bytes`, native gradients, trainable observable coefficients, unsupported operations, and finite shots. PennyLane 0.45.1 does not support broadcasted-parameter gradients through its transform path; broadcasted forward execution is supported. Its PennyLane tracker records batches, tape executions, results, resources, and per-measurement Pauli propagation statistics without reporting analytic calls as shots. The C++ propagation API temporarily defaults to `HashPauliSum`; `SortedPauliSum` remains an explicit reference backend. `max_terms` limits canonical initial terms and each gate's pre-merge nonzero candidates. `max_input_contributions` limits entries per measurement in the native input. Python counts entries after PennyLane builds its PauliSentence. `max_workspace_bytes` is reserved and explicitly rejected. See [the SDS](docs/SDS.md) for truncation and resource semantics, and [the native benchmark](benchmarks/README.md) for the M2 scaling baseline.

Run the two-wire analytic VQE example with `uv run --no-sync python examples/vqe.py`. It uses parameter-shift through PennyLane and checks that ten gradient steps lower the energy.

For optimized validation and benchmarks:

```sh
./scripts/check-core.sh core-test-release
uv build --wheel
```

Developer presets use Debug; wheel builds use Release. Debug timings are unsuitable for performance conclusions. Julia is a development-only reference; the [pinned reference environment and exporter](reference/julia/README.md) do not add a Julia runtime dependency to the package.

## Branch workflow

`main` holds released history; `develop` integrates ongoing work. New independent features start from `origin/develop` as `feature/yyyymmdd-featdescription` and target develop via PR. Follow-up work continues its explicitly identified branch. `release/**` starts at a develop release cutoff, merges to main after validation and back into develop; `hotfix/**` starts from the affected main release and propagates to main, develop and affected release branches. Tag released revisions.

main/develop should require PRs, CI and review. The actual protection configuration and pending actions are recorded in CONTEXT. Commit, push and merge follow task authorization; read-only reviews do not modify the repository. The current feature branch is the explicitly authorized rename of the original initial-development branch.
