#include <pauliprop/algebra/pauli_word.hpp>

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>

#include <string>

namespace nb = nanobind;

// nanobind generates ABI and callback code inside this macro.
// NOLINTBEGIN(bugprone-signed-bitwise, performance-unnecessary-value-param,
// readability-identifier-length)
NB_MODULE(_core, module) {
    module.doc() = "C++ core bindings for PennyLane Pauli Propagation.";
    module.attr("__version__") = "0.1.0";
    module.def(
        "pauli_word_weight",
        [](const std::string& word) { return pauliprop::PauliWord<8>::from_string(word).weight(); },
        "Count non-identity factors in an internal-wire-order Pauli string.");
}
// NOLINTEND(bugprone-signed-bitwise, performance-unnecessary-value-param,
// readability-identifier-length)
