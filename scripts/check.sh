#!/bin/sh
set -eu

if command -v brew >/dev/null 2>&1; then
    . scripts/dev-env.sh
fi

# Native sources are not tracked by uv's default editable cache key. Force a
# rebuild and installation before running Python tests against the installed module.
uv sync --locked --group dev --reinstall-package pennylane-pauliprop
uv run --no-sync ruff check python tests examples benchmarks/measure_runtime.py benchmarks/m9/measure.py benchmarks/m11/measure.py benchmarks/m12 scripts/generate_julia_fixture.py scripts/check-wheel.py scripts/check-release-candidate.py
uv run --no-sync ruff format --check python tests examples benchmarks/measure_runtime.py benchmarks/m9/measure.py benchmarks/m11/measure.py benchmarks/m12 scripts/generate_julia_fixture.py scripts/check-wheel.py scripts/check-release-candidate.py
python3 benchmarks/m12/report.py benchmarks/m12/macos.jsonl benchmarks/m12/wsl.jsonl
python3 scripts/generate_julia_fixture.py --check

rg --files cpp benchmarks -g '*.cpp' -g '*.hpp' -g '*.h' | xargs clang-format --dry-run --Werror

cmake --preset test
cmake --build --preset test
rg --files cpp -g '*.cpp' -g '*.cc' | xargs clang-tidy -p build/test --warnings-as-errors='*'
ctest --preset test
uv run --no-sync pytest
uv run --no-sync python examples/vqe.py

cmake -S . -B build/benchmark -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DPAULIPROP_BUILD_PYTHON=OFF -DPAULIPROP_BUILD_BENCHMARKS=ON
cmake --build build/benchmark
clang-tidy -p build/benchmark benchmarks/propagation_scaling.cpp --warnings-as-errors='*'
./build/benchmark/pauliprop_bench > build/benchmark/scaling.csv
