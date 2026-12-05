#include <pauliprop/differentiation/gradient.hpp>
#include <pauliprop/propagation/propagator.hpp>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/string_view.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

namespace {
using NativeGate = std::tuple<std::string, std::vector<pauliprop::Wire>, pauliprop::Scalar>;
using NativeTerm = std::pair<std::string, pauliprop::Scalar>;
using NativeStats = std::tuple<pauliprop::Scalar, pauliprop::Scalar, std::size_t, std::size_t,
                               std::size_t, std::size_t>;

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

pauliprop::Pauli pauli_for_char(char value) {
    switch (value) {
    case 'I':
        return pauliprop::Pauli::I;
    case 'X':
        return pauliprop::Pauli::X;
    case 'Y':
        return pauliprop::Pauli::Y;
    case 'Z':
        return pauliprop::Pauli::Z;
    default:
        throw std::invalid_argument("Pauli rotation word must contain only I, X, Y, Z");
    }
}

pauliprop::PropagationWord multiwire_generator(std::uint32_t num_wires, const std::string& name,
                                               const std::vector<pauliprop::Wire>& wires) {
    using namespace pauliprop;
    std::string word;
    if (name == "MultiRZ") {
        word.assign(wires.size(), 'Z');
    } else if (name.starts_with("Ising")) {
        if (wires.size() != 2) {
            throw std::invalid_argument("Ising rotation requires two wires");
        }
        word.assign(2, name.back());
    } else {
        word = name.substr(std::string{"PauliRot:"}.size());
    }
    if (word.size() != wires.size()) {
        throw std::invalid_argument("Pauli rotation word and wire counts differ");
    }
    PropagationWord generator{num_wires};
    std::array<bool, PropagationWord::capacity> seen{};
    for (std::size_t index = 0; index < wires.size(); ++index) {
        const auto wire = wires[index];
        if (seen[wire]) {
            throw std::invalid_argument("Pauli rotation requires distinct wires");
        }
        seen[wire] = true;
        generator.set(wire, pauli_for_char(word[index]));
    }
    return generator;
}

pauliprop::Circuit make_circuit(std::uint32_t num_wires,
                                const std::vector<pauliprop::Wire>& one_wires,
                                const std::vector<NativeGate>& gates) {
    using namespace pauliprop;
    Circuit circuit{num_wires, BasisState::from_one_wires(num_wires, one_wires), {}};
    circuit.gates.reserve(gates.size());
    for (const auto& [name, wires, angle] : gates) {
        if (!std::isfinite(angle)) {
            throw std::invalid_argument("Native gate angle must be finite");
        }
        for (const auto wire : wires) {
            if (wire >= num_wires) {
                throw std::invalid_argument("Native gate wire index is out of range");
            }
        }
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
        } else if (name == "MultiRZ" || name == "IsingXX" || name == "IsingYY" ||
                   name == "IsingZZ" || name.starts_with("PauliRot:")) {
            const auto generator = multiwire_generator(num_wires, name, wires);
            circuit.gates.emplace_back(PauliRotationOperation{generator, angle});
        } else {
            circuit.gates.emplace_back(CliffordOperation{clifford_gate(name), wires});
        }
    }
    return circuit;
}

auto make_terms(const std::vector<NativeTerm>& observable) {
    using namespace pauliprop;
    std::vector<Term<PropagationWord>> terms;
    terms.reserve(observable.size());
    for (const auto& [word, coeff] : observable) {
        terms.push_back({PropagationWord::from_string(word), coeff});
    }
    return terms;
}

NativeStats pack_stats(const pauliprop::PropagationStats& stats) {
    return {stats.discarded_l1,    stats.discarded_l2_squared, stats.peak_terms,
            stats.generated_terms, stats.merged_terms,         stats.discarded_terms};
}

std::pair<std::vector<pauliprop::Scalar>, std::vector<NativeStats>> execute_native_with_stats(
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
    propagation_detail::validate_circuit(circuit, options);
    std::vector<Scalar> results;
    std::vector<NativeStats> statistics;
    results.reserve(observables.size());
    statistics.reserve(observables.size());
    for (const auto& measurement : observables) {
        const auto result = propagate(circuit, make_terms(measurement), options);
        results.push_back(result.expectation);
        statistics.push_back(pack_stats(result.stats));
    }
    return {std::move(results), std::move(statistics)};
}

std::vector<pauliprop::Scalar> execute_native(
    std::uint32_t num_wires, const std::vector<pauliprop::Wire>& one_wires,
    const std::vector<NativeGate>& gates, const std::vector<std::vector<NativeTerm>>& observables,
    pauliprop::Scalar min_abs_coeff, std::optional<std::uint32_t> max_weight,
    std::optional<std::size_t> max_terms, std::optional<std::size_t> max_input_contributions) {
    return execute_native_with_stats(num_wires, one_wires, gates, observables, min_abs_coeff,
                                     max_weight, max_terms, max_input_contributions)
        .first;
}
using NativePropagationOptions = std::tuple<pauliprop::Scalar, std::optional<std::uint32_t>,
                                            std::optional<std::size_t>, std::optional<std::size_t>>;
using NativeGradientResult =
    std::tuple<std::vector<pauliprop::Scalar>, std::vector<std::vector<pauliprop::Scalar>>,
               std::vector<NativeStats>, std::vector<bool>, std::vector<NativeStats>>;

void validate_product(const std::optional<std::vector<pauliprop::Scalar>>& product,
                      std::size_t expected_size, const char* shape_error) {
    if (!product) {
        return;
    }
    if (product->size() != expected_size) {
        throw std::invalid_argument(shape_error);
    }
    for (const auto value : *product) {
        pauliprop::detail::check_coefficient(value);
    }
}

NativeGradientResult differentiate_native(
    std::uint32_t num_wires, const std::vector<pauliprop::Wire>& one_wires,
    const std::vector<NativeGate>& gates, const std::vector<std::vector<NativeTerm>>& observables,
    const std::vector<std::size_t>& slots, const NativePropagationOptions& propagation_options,
    std::string_view semantics, std::size_t max_gradient_terms,
    const std::optional<std::vector<pauliprop::Scalar>>& direction,
    const std::optional<std::vector<pauliprop::Scalar>>& cotangents) {
    using namespace pauliprop;
    const auto circuit = make_circuit(num_wires, one_wires, gates);
    const auto& [threshold, weight, terms, contributions] = propagation_options;
    const PropagationOptions options{threshold, weight, terms, contributions, std::nullopt};
    GradientOptions gradient_options{GradientSemantics::Exact, max_gradient_terms};
    if (semantics == "local_truncated") {
        gradient_options.semantics = GradientSemantics::LocalTruncated;
    } else if (semantics == "approximate_rewind") {
        gradient_options.semantics = GradientSemantics::ApproximateRewind;
    } else if (semantics != "exact") {
        throw std::invalid_argument("Unknown gradient semantics");
    }
    gradient_detail::validate_gradient(circuit, options, gradient_options, direction.has_value());
    gradient_detail::validate_slots(circuit, slots);
    if (direction && cotangents) {
        throw std::invalid_argument("Specify only one derivative product");
    }
    validate_product(direction, slots.size(), "Tangent shape must match trainable parameters");
    validate_product(cotangents, observables.size(),
                     "Cotangent shape must match expectation measurements");

    NativeGradientResult output;
    auto& [values, derivatives, statistics, boundary, rewind_stats] = output;
    if (cotangents) {
        derivatives.emplace_back(slots.size(), 0.0);
    }
    for (std::size_t index = 0; index < observables.size(); ++index) {
        const auto observable = make_terms(observables[index]);
        auto result = direction
                          ? differentiate_jvp(circuit, observable, slots, *direction, options,
                                              gradient_options)
                          : differentiate(circuit, observable, slots, options, gradient_options);
        values.push_back(result.expectation);
        statistics.push_back(pack_stats(result.stats));
        boundary.push_back(result.near_truncation_boundary);
        if (result.rewind_stats) {
            rewind_stats.push_back(pack_stats(*result.rewind_stats));
        }
        if (cotangents) {
            for (std::size_t slot = 0; slot < slots.size(); ++slot) {
                auto& accumulated = derivatives.front()[slot];
                accumulated =
                    detail::checked_sum(accumulated, (*cotangents)[index] * result.gradient[slot]);
            }
        } else {
            derivatives.push_back(std::move(result.gradient));
        }
    }
    return output;
}
} // namespace

namespace nb = nanobind;

// nanobind generates ABI and callback code inside this macro.
// NOLINTBEGIN(bugprone-signed-bitwise, performance-unnecessary-value-param,
// readability-identifier-length)
NB_MODULE(_core, module) {
    module.doc() = "C++ core bindings for PennyLane Pauli Propagation.";
    module.attr("__version__") = PAULIPROP_VERSION;
    module.def(
        "pauli_word_weight",
        [](const std::string& word) { return pauliprop::PauliWord<8>::from_string(word).weight(); },
        "Count non-identity factors in an internal-wire-order Pauli string.");
    module.def("differentiate_native", &differentiate_native,
               "Compute first-order derivatives of analytic expectations.");
    module.def("execute_native", &execute_native, "Execute analytic Pauli expectation values.");
    module.def("execute_native_with_stats", &execute_native_with_stats,
               "Execute analytic expectations and return per-measurement propagation statistics.");
}
// NOLINTEND(bugprone-signed-bitwise, performance-unnecessary-value-param,
// readability-identifier-length)
