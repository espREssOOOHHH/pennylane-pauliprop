#include <nanobind/nanobind.h>

namespace nb = nanobind;

// nanobind generates ABI and callback code inside this macro.
// NOLINTBEGIN(bugprone-signed-bitwise, performance-unnecessary-value-param,
// readability-identifier-length)
NB_MODULE(_core, module) {
    module.doc() = "C++ core bindings for PennyLane Pauli Propagation.";
    module.attr("__version__") = "0.1.0";
}
// NOLINTEND(bugprone-signed-bitwise, performance-unnecessary-value-param,
// readability-identifier-length)
