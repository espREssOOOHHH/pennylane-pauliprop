#!/bin/sh
# Usage: ./scripts/check-core.sh [core-test core-test-sanitized core-test-tsan core-test-release]
set -eu

if command -v brew >/dev/null 2>&1; then
    . scripts/dev-env.sh
fi

if [ "$#" -eq 0 ]; then
    set -- core-test
fi
for preset in "$@"; do
    case "$preset" in
        core-test|core-test-sanitized|core-test-tsan|core-test-release) ;;
        *) echo "Unknown core test preset: $preset" >&2; exit 2 ;;
    esac
    cmake --preset "$preset"
    cmake --build --preset "$preset"
    ctest --preset "$preset"
done
