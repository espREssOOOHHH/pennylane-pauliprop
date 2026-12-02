#include <pauliprop/propagation/propagator.hpp>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <array>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

namespace {
using NativeGate = std::tuple<std::string, std::vector<pauliprop::Wire>, pauliprop::Scalar>;
using NativeTerm = std::pair<std::string, pauliprop::Scalar>;

pauliprop::CliffordGate clifford_gate(std::string_view name) {
    static constexpr std::array<std::pair<std::string_view, pauliprop::CliffordGate>, 10> names{
        {
            {"PauliX", pauliprop::CliffordGate::X},
            {"PauliY", pauliprop::CliffordGate::Y},
            {"PauliZ", pauliprop::CliffordGate::Z},
            {"Hadamard", pauliprop::CliffordGate::H},
            {"S", pauliprop::CliffordGate::S},
            {"Adjoint(S)", pauliprop::CliffordGate::SAdjoint},
            {"CNOT", pauliprop::CliffordGate::CNOT},
            {"CY", pauliprop::CliffordGate::CY},
            {"CZ", pauliprop::CliffordGate::CZ},
            {"SWAP", pauliprop::CliffordGate::SWAP},
        },
    };
    for (const auto& [label, gate] : names) {
        if (name == label) {
            return gate;
        }
    }
    throw std::invalid_argument("Unsupported native gate: " + std::string{name});
}

pauliprop::Pauli rotation_pauli(std::string_view name) {
    if (name == "RX") {
        return pauliprop::Pauli::X;
    }
    if (name == "RY") {
        return pauliprop::Pauli::Y;
    }
    return pauliprop::Pauli::Z;
}

pauliprop::Circuit make_circuit(std::uint32_t num_wires,
                                const std::vector<pauliprop::Wire>& one_wires,
                                const std::vector<NativeGate>& gates) {
    using namespace pauliprop;
    Circuit circuit{num_wires, BasisState::from_one_wires(num_wires, one_wires), {}};
    circuit.gates.reserve(gates.size());
    for (const auto& [name, wires, angle] : gates) {
        if (name == "Identity") {
            circuit.gates.emplace_back(IdentityOperation{});
        } else if (name == "GlobalPhase") {
            circuit.gates.emplace_back(GlobalPhaseOperation{});
        } else if (name == "RX" || name == "RY" || name == "RZ") {
            if (wires.size() != 1) {
                throw std::invalid_argument("Rotation requires one wire");
            }
            PropagationWord generator{num_wires};
            generator.set(wires.front(), rotation_pauli(name));
            circuit.gates.emplace_back(PauliRotationOperation{generator, angle});
        } else {
            circuit.gates.emplace_back(CliffordOperation{clifford_gate(name), wires});
        }
    }
    return circuit;
}

std::vector<pauliprop::Scalar> execute_native(
    std::uint32_t num_wires, const std::vector<pauliprop::Wire>& one_wires,
    const std::vector<NativeGate>& gates, const std::vector<std::vector<NativeTerm>>& observables,
    pauliprop::Scalar min_abs_coeff, std::optional<std::uint32_t> max_weight,
    std::optional<std::size_t> max_terms, std::optional<std::size_t> max_input_contributions) {
    using namespace pauliprop;
    const auto circuit = make_circuit(num_wires, one_wires, gates);
    PropagationOptions options;
    options.min_abs_coeff = min_abs_coeff;
    options.max_weight = max_weight;
    options.max_terms = max_terms;
    options.max_input_contributions = max_input_contributions;
    std::vector<Scalar> results;
    results.reserve(observables.size());
    for (const auto& measurement : observables) {
        std::vector<Term<PropagationWord>> terms;
        terms.reserve(measurement.size());
        for (const auto& [word, coeff] : measurement) {
            terms.push_back({PropagationWord::from_string(word), coeff});
        }
        results.push_back(propagate(circuit, terms, options).expectation);
    }
    return results;
}
} // namespace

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
    module.def("execute_native", &execute_native, "Execute analytic Pauli expectation values.");
}
// NOLINTEND(bugprone-signed-bitwise, performance-unnecessary-value-param,
// readability-identifier-length)
