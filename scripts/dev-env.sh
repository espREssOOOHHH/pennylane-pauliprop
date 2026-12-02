#!/bin/sh
# Source this file to select Homebrew LLVM and expose the libomp CMake package.

if ! command -v brew >/dev/null 2>&1; then
    echo "Homebrew is required; install the dependencies listed in Brewfile first." >&2
    return 1 2>/dev/null || exit 1
fi

BREW_PREFIX="$(brew --prefix)"
# CI pins LLVM 18; prefer the same version locally when installed. An explicit
# prefix allows another supported toolchain without rewriting the script.
PAULIPROP_LLVM_DIR="${PAULIPROP_LLVM_PREFIX:-${BREW_PREFIX}/opt/llvm@18}"
if [ ! -d "$PAULIPROP_LLVM_DIR" ]; then
    PAULIPROP_LLVM_DIR="${BREW_PREFIX}/opt/llvm"
fi
LLVM_BIN="${PAULIPROP_LLVM_DIR}/bin"
LIBOMP_PREFIX="${BREW_PREFIX}/opt/libomp"

if [ -d "$LLVM_BIN" ]; then
    PATH="${LLVM_BIN}:${PATH}"
    export PATH
    CC="${CC:-${LLVM_BIN}/clang}"
    CXX="${CXX:-${LLVM_BIN}/clang++}"
    export CC CXX
fi

if [ -d "$LIBOMP_PREFIX" ]; then
    OpenMP_ROOT="$LIBOMP_PREFIX"
    CMAKE_PREFIX_PATH="${LIBOMP_PREFIX}${CMAKE_PREFIX_PATH:+:${CMAKE_PREFIX_PATH}}"
    export OpenMP_ROOT CMAKE_PREFIX_PATH
fi

unset BREW_PREFIX LLVM_BIN LIBOMP_PREFIX PAULIPROP_LLVM_DIR

