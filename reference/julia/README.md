# Julia reference baseline

This environment is a development oracle for the C++ port. Julia and
PauliPropagation are **not** runtime, wheel, build, or Python package dependencies.
The committed fixture is readable without Julia.

## Pinned source and provenance

- Julia **1.12.7** (the exact version is required by `Project.toml` and the exporter).
- [PauliPropagation.jl v0.9.2](https://github.com/SparqleSim/PauliPropagation.jl/tree/v0.9.2),
  commit `26d7f2d33c0ee986c876727901f7e196b08c55e8`.
- JSON.jl **0.21.4**; all transitive packages are recorded in `Manifest.toml`.
- The exact upstream revision is recorded in both the Project source declaration
  and the generated Manifest. Do not use `Pkg.update()` when regenerating fixtures.
- Upstream is licensed under Apache-2.0; its license is preserved in
  [`UPSTREAM_LICENSE`](UPSTREAM_LICENSE). No `NOTICE` file was present in the
  pinned checkout. No upstream implementation source has been copied or ported
  into this directory; `export_fixtures.jl` calls the installed package's public API.
  The upstream author listed in its Project is Manuel S. Rudolph.

The output embeds the upstream revision, Julia/JSON versions, and SHA-256 digests
of the Project, Manifest, and exporter. It has no timestamp or machine-specific
absolute path. A reference update must review the lockfile and fixture diff together.

## Generate and verify

From the repository root, using the official Julia 1.12.7 executable on `PATH`:

```sh
julia --startup-file=no --project=reference/julia -e 'using Pkg; Pkg.instantiate()'
JULIA_NUM_THREADS=1 julia --startup-file=no --project=reference/julia reference/julia/export_fixtures.jl
```

An isolated depot can be selected with `JULIA_DEPOT_PATH=/path/to/reference-depot`
for both commands. This is useful for keeping the reference toolchain separate
from personal Julia packages. The first command downloads the locked environment;
subsequent exports use it without resolving or updating dependencies.

To check deterministic output and that export leaves the lockfile unchanged:

```sh
shasum -a 256 reference/julia/Project.toml reference/julia/Manifest.toml > /tmp/pauliprop-lock.before
JULIA_NUM_THREADS=1 julia --startup-file=no --project=reference/julia reference/julia/export_fixtures.jl /tmp/pauliprop-fixture-a.json
JULIA_NUM_THREADS=1 julia --startup-file=no --project=reference/julia reference/julia/export_fixtures.jl /tmp/pauliprop-fixture-b.json
cmp /tmp/pauliprop-fixture-a.json /tmp/pauliprop-fixture-b.json
cmp /tmp/pauliprop-fixture-a.json tests/fixtures/julia/pauliprop_v0.9.2.json
shasum -a 256 reference/julia/Project.toml reference/julia/Manifest.toml > /tmp/pauliprop-lock.after
cmp /tmp/pauliprop-lock.before /tmp/pauliprop-lock.after
```

The exporter also asserts that stepping through individual gates gives exactly
the same canonical result as one complete upstream circuit propagation. The
zero-primal gradient fixture is checked against the expected value and a
parameter-shift calculation. This validates the exported reference, and does
not establish that the C++ propagation or gradient implementation exists.

## Fixture schema and scope

[`tests/fixtures/julia/pauliprop_v0.9.2.json`](../../tests/fixtures/julia/pauliprop_v0.9.2.json)
contains:

- All sixteen one-wire products, exact global phase exponent `k` in `i^k`,
  commutation, and product weight (M1/T01–T02).
- Multi-limb products at wires 63/64, 127/128, 255/256, and 510/511 (M1/T03).
- A two-wire RX/RY/RZ/CNOT circuit with fixed parameters, both exact propagation
  and coefficient threshold `0.2`. Each Heisenberg step records the original
  circuit gate index, merged coefficients, a keep mask aligned with those terms,
  retained coefficients, and the `|00>` expectation (future M2/T07–T13 oracle).
- A separate merge-before-truncate case including duplicate accumulation,
  cancellation, and coefficients exactly on the `0.01` threshold.
- An untruncated RY(0)/X example whose expectation is zero and derivative is one,
  using upstream `rewindgradient`, cross-checked with parameter shift. This
  prepares the M4 gradient regression without changing M1 acceptance scope.

All coefficients are FP64, execution uses one Julia thread, and the exporter
sets `min_abs_coeff` explicitly. Exact zero coefficients are omitted in canonical
term lists. Other small floating-point coefficients are retained in exact mode;
consumers should use the SDS numerical tolerance when comparing coefficients.
Fixtures are small deterministic baselines, not a complete M2/M4 acceptance suite.

## Wire, phase, and ordering conventions

Julia qubit `j` maps to C++ internal wire `j - 1`. A fixture Pauli string's first
character describes wire 0, its second describes wire 1, and so on. This agrees
with upstream `inttostring`'s ascending qubit order after the explicit index
conversion. It does not describe PennyLane's matrix basis order.

Circuit entries are listed in ordinary Schrödinger execution order. Heisenberg
propagation computes `U† O U` and visits those entries in reverse order. CNOT's
wire array is `[control, target]`. Rotations use `exp(-i theta P / 2)`, and algebra
phases multiply the canonical Hermitian Pauli word.

Fixture term arrays use lexicographic Pauli-string order for stable serialization.
This is independent of the C++ container's internal ordering; compare canonical
word/coefficient maps or sort converted snapshots before comparison. `kept_mask`
is aligned with the step's `merged_terms`, and truncation removes a merged term
only when `abs(coeff) < min_abs_coeff`.
