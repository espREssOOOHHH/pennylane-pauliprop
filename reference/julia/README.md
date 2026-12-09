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

When the native and lowered schedules match, the exporter asserts that
stepping through individual native gates gives the same canonical result as
one complete upstream propagation. The
zero-primal gradient fixture is checked against the expected value and a
parameter-shift calculation. This validates the exported reference, and does
not establish that the C++ propagation or gradient implementation exists.

## Fixture schema and scope

[`tests/fixtures/julia/pauliprop_v0.9.2.json`](../../tests/fixtures/julia/pauliprop_v0.9.2.json)
contains 203 forward cases and 1,376 reverse steps, plus the algebra and
gradient records. Its forward cases carry raw contributions, the canonical
initial map, computational basis one-bit indices, ordered gates, truncation
settings, and both reference semantics:

- **J-SDS** runs each gate in untruncated Julia and applies the SDS coefficient
  and weight mask to the merged map. Identity and GlobalPhase preserve the map.
  Both C++ storage backends check the merged and retained maps, actual keep
  decisions, expectation, discarded terms and norms, and full-circuit result.
- **Native Julia** runs unmodified `PauliSum` propagation at the same settings.
  The fixture records the native maps for the lowered circuit and the direct
  native result for the specified native circuit. The C++ tests explicitly
  reproduce the two documented shortcut differences and validate the matching
  final maps where the reference results coincide.

The cases include fixed-seed mixed circuits at 2/4/8/12 wires, wide sparse
rotations and reversed CNOTs through 512 wires, Clifford products, ordered Pauli
rotation generators, merge-before-truncate, binary-exact threshold neighbors,
and independent versus combined measurements. The 16 one-wire products and
four wide products are consumed by the C++ algebra test. The existing
zero-primal Rewind fixture remains available for M4.

Python integration tests execute Julia-derived circuits against the installed
native extension. They also use PennyLane's exact simulator and independent
dense conjugation for device-side compound and adjoint schedules. See
[the M3 parity decision](../../docs/adr/2026-12-04_m3-forward-parity.md) for the
intentional differences.

Coefficients and rotation angles are FP64, Julia runs single-threaded, and
options are explicit. In particular, special angles use the serialized FP64
value instead of Julia's symbolic irrational constants.
Exact zero coefficients are omitted from canonical maps. Other small
floating-point coefficients are retained.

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

## Rewind gradient reference

`export_gradients.jl` generates `tests/fixtures/julia/rewind_v0.9.2.json` in the
same locked environment:

```sh
JULIA_NUM_THREADS=1 julia --startup-file=no --project=reference/julia reference/julia/export_gradients.jl
```

The fixture records upstream `rewindgradient` values and per-rotation gradients,
alongside untruncated parameter-shift gradients. It covers special angles,
cancellation, coefficient and weight cutoffs, a nonzero basis state, and
truncated circuits at depths 2, 6, 16, and 32. The Python tests check the
exporter hash, the native estimate, and the independent exact gradient.

The Rewind fixture records the locked package tree and hashes of the exporter,
Project, and Manifest. It includes upstream native results, SDS-normalized
forward and undo traces, and normalized local derivatives from parameter
shifts with masks held fixed. The native and SDS-normalized Clifford shortcut
have separate expected values.

For a reproducibility check without changing the checked-in fixture:

```sh
replay=$(mktemp)
JULIA_NUM_THREADS=1 julia --startup-file=no --project=reference/julia \
  reference/julia/export_gradients.jl "$replay"
cmp "$replay" tests/fixtures/julia/rewind_v0.9.2.json
rm "$replay"
```
