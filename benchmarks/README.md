# Native propagation scaling baseline

Build a Release binary and record its CSV output:

```sh
cmake -S . -B build/benchmark -G Ninja -DCMAKE_BUILD_TYPE=Release -DPAULIPROP_BUILD_PYTHON=OFF -DPAULIPROP_BUILD_BENCHMARKS=ON
cmake --build build/benchmark
./build/benchmark/pauliprop_bench
```

The benchmark constructs 16-wire distinct I/Z words and propagates them through one H gate. Timed work includes the initial sum construction, one gate, and final sorted snapshot. Each configuration runs once; timings are a scaling smoke test, not a statistically stable performance claim. The sorted backend remains a correctness reference because its public atomic `add` scans dirty entries.

On 2026-12-02, macOS 27.2.1 arm64, Apple Clang 21.0.0, Release build:

| Backend | 2,000 | 4,000 | 8,000 | 16,000 |
|---|---:|---:|---:|---:|
| Hash ms | 2.65 | 1.61 | 3.51 | 7.09 |
| Sorted ms | 18.43 | 31.64 | 110.84 | 435.62 |

The hash backend is the temporary propagation default. Runtime width dispatch is tracked for M5; this M2 engine still uses `PauliWord<8>` for every circuit width.
