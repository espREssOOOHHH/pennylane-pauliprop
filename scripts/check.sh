#!/bin/sh
set -eu

if command -v brew >/dev/null 2>&1; then
    . scripts/dev-env.sh
fi

uv run ruff check python tests
uv run ruff format --check python tests

rg --files cpp -g '*.cpp' -g '*.hpp' -g '*.h' | xargs clang-format --dry-run --Werror

cmake --preset test
cmake --build --preset test
rg --files cpp -g '*.cpp' -g '*.cc' | xargs clang-tidy -p build/test --warnings-as-errors='*'
ctest --preset test
uv run pytest
