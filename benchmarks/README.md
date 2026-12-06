# Propagation and device benchmarks

Build and run the native scaling benchmark:

```sh
cmake -S . -B build/benchmark -G Ninja -DCMAKE_BUILD_TYPE=Release -DPAULIPROP_BUILD_PYTHON=OFF -DPAULIPROP_BUILD_BENCHMARKS=ON
cmake --build build/benchmark
./build/benchmark/pauliprop_bench
```

The program propagates 2,000–16,000 distinct 16-wire I/Z words through a single
Hadamard. The measurement includes the initial sum, one gate and a final sorted
snapshot. The quality gate uses it as a smoke test. For comparisons, run the
program multiple times under the same build and hardware conditions.

## PennyLane runtime samples

Install the Release extension into the project environment, then collect raw
CSV samples and JSON metadata:

```sh
source scripts/dev-env.sh
uv sync --locked --group dev --reinstall-package pennylane-pauliprop
mkdir -p build/m5
uv run --no-sync python benchmarks/measure_runtime.py build/m5/runtime --build 'Clang 23.1.6 Release'
```

The script uses seed 20261206, two warmups and five measured repetitions by
default. It measures Clifford and mixed analytical forward execution with Hash
and Sorted, and exact Jacobians with the Hash gradient engine. Each workload
uses 16 measurements and runs with 1, 2, 4 and 8 threads. Every output is
checked against the serial Hash result. JSON includes the platform, toolchain
description, Git revision, wall times, median absolute deviation, accuracy checks and the benchmark process peak RSS. Results
with small tapes may be dominated by Python and worker-startup costs.

The M5 matrix includes exact Jacobian and VJP, fixed-mask truncated Jacobian,
and Rewind VJP. Reported errors compare each thread configuration with the
same serial semantics and, where applicable, the untruncated gradient. The
small-width forward cases also run against PennyLane's `default.qubit`.
A separate tracker pass records the native workspace peak, term counts and
discarded norm. This instrumentation is outside the timed samples.

The pinned Julia reference can run the matching 16-wire Hadamard workload.
First-call time, warmups and steady samples are labeled separately:

```sh
JULIA_NUM_THREADS=1 julia --startup-file=no --project=reference/julia \
  reference/julia/benchmark_forward.jl > build/m5/julia-forward.csv
```
