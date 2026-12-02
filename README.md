# PennyLane Pauli Propagation

A C++20 Pauli propagation simulator exposed as a PennyLane CPU device. The planned implementation is independent of the Julia runtime and uses nanobind for the Python boundary.

The first C++ core milestone now includes fixed-width Pauli words, Pauli multiplication and commutation, wire-label mapping, and hash/sorted sparse sums. Circuit propagation, expectation evaluation, and differentiation are still to come.

## Local setup

The project uses Python 3.13, uv, CMake, and Ninja. Install the native development tools listed in the Brewfile with:

    brew bundle install --file Brewfile

Load the local compiler environment, then create the Python environment and build the editable package with:

    source scripts/dev-env.sh
    uv sync --group dev

The default CMake preset builds a Debug C++20 extension. OpenMP is optional and disabled by default; enable it with `-DPAULIPROP_ENABLE_OPENMP=ON` after installing the Brewfile dependencies. The Homebrew LLVM package provides clang-format and clang-tidy. C++ formatting follows LLVM style; clang-tidy, Ruff, Catch2/CTest, and pytest are used by the local quality-check script and CI.

Run the full local quality gate after syncing dependencies:

    ./scripts/check.sh

The standalone C++ core tests do not require Python or nanobind:

    cmake --preset core-test
    cmake --build --preset core-test
    ctest --preset core-test

Run the same suite with AddressSanitizer and UndefinedBehaviorSanitizer using the `core-test-sanitized` preset.

The plugin name planned for PennyLane is `pauliprop.cpu`. It will become executable when the propagation engine is implemented.

The four-stage implementation roadmap, phase gates, and verification details are in docs/research/2026-12-01_research-plan.md. The research plan treats approximate propagation gradients as a separate semantic choice because hard truncation is not differentiable at its threshold.

