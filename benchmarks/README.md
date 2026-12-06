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
