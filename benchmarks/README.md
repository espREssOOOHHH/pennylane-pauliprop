# Propagation and device benchmarks

## Matched C++ and Julia microbenchmark

Run the C++ Release and pinned Julia programs on the same machine:

```sh
source scripts/dev-env.sh
mkdir -p build/m5/review
cmake -S . -B build/benchmark -G Ninja -DCMAKE_BUILD_TYPE=Release -DPAULIPROP_BUILD_PYTHON=OFF -DPAULIPROP_BUILD_BENCHMARKS=ON
cmake --build build/benchmark
./build/benchmark/pauliprop_bench > build/m5/review/cpp-forward.csv
JULIA_NUM_THREADS=1 julia --startup-file=no --project=reference/julia \
  reference/julia/benchmark_forward.jl > build/m5/review/julia-forward.csv
```

Both programs propagate 2,000–16,000 distinct 16-wire I/Z words through a
single Hadamard from the all-zero basis state. The timed boundary includes
canonical input construction, one propagation step, a sorted output snapshot
and the expectation. Every sample checks the output count and expectation
against the same analytic values. The C++ program runs Hash and Sorted at
one limb (the width selected by the 16-wire Device) and at eight limbs (the
generic-capacity core baseline). Julia v0.9.2 uses its native Hash representation.
The CSVs include one first call per configuration, two warmups, five steady
samples, the steady median and median absolute deviation (MAD). Julia JIT
compilation can contribute to the first call in the process. Use the steady
samples for comparisons of this core workload. The repository quality gate
runs the C++ program as a smoke test.

## PennyLane runtime samples

Rebuild and install the Release extension, then record the raw benchmark:

```sh
source scripts/dev-env.sh
uv sync --locked --group dev --reinstall-package pennylane-pauliprop
mkdir -p build/m5/review
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  uv run --no-sync python benchmarks/measure_runtime.py build/m5/review/runtime \
  --build 'Clang 23.1.6 Release'
```

The script uses seed 20261206, two warmups and five measured repetitions by
default. The default matrix includes 8/16/65-wire Clifford and mixed forward
(Hash and Sorted), exact Jacobian and VJP, LocalTruncated Jacobian and Rewind
VJP (the Hash gradient engine). The 129/257/512-wire rows cover forward
performance at wider dispatch sizes. Every workload runs 16 measurements
with 1/2/4/8 PauliProp threads. At up to eight wires, forward rows include
`default.qubit` and, when installed and loadable, `lightning.qubit`. All
forward measurements call the Devices' `execute(tape)` directly with a
Tracker active. Gradient measurements use the joint Device APIs. Native
workspace peaks come from the same tracked calls used for timing. The JSON
lists each timed call's peak and the CSV includes it beside that call's
elapsed time.

Each case runs in a fresh, isolated child process. Its RSS high-water mark
includes imports, tape creation, warmup, and the timed calls. It is read
before computing reference results. The top-level RSS field describes the
parent orchestration process. Requested live native workspace and child RSS
are different measurements. The JSON records the revision and dirty state,
versions, build label, and thread environment.

Thread/backend consistency is measured against a one-thread Hash reference
under the same semantics. LocalTruncated and Rewind also report relative
L2, maximum absolute error, and cosine against untruncated Exact gradients.
A relative error with zero reference norm or a cosine with either vector
zero is null, with the corresponding zero-vector status in the row. Compare
accuracy, runtime and memory only within matched workloads and execution
boundaries. Report the untruncated error alongside any approximate-gradient
performance results.
