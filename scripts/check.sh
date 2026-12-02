#!/bin/sh
set -eu

if command -v brew >/dev/null 2>&1; then
    . scripts/dev-env.sh
fi

# Native sources are not tracked by uv's default editable cache key. Force a
# rebuild and installation before running Python tests against the installed module.
uv sync --locked --group dev --reinstall-package pennylane-pauliprop
uv run --no-sync ruff check python tests
uv run --no-sync ruff format --check python tests
python3 scripts/generate_julia_fixture.py --check

rg --files cpp -g '*.cpp' -g '*.hpp' -g '*.h' | xargs clang-format --dry-run --Werror

cmake --preset test
cmake --build --preset test
rg --files cpp -g '*.cpp' -g '*.cc' | xargs clang-tidy -p build/test --warnings-as-errors='*'
ctest --preset test
uv run --no-sync pytest
