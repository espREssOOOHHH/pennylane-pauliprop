#include <pauliprop/differentiation/gradient.hpp>
#include <pauliprop/propagation/propagator.hpp>
#include <pauliprop/runtime/ordered_workers.hpp>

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

template <typename Word>
Word multiwire_generator(std::uint32_t num_wires, const std::string& name,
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
    Word generator{num_wires};
    std::array<bool, Word::capacity> seen{};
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

template <typename Word = pauliprop::PropagationWord>
pauliprop::BasicCircuit<Word> make_circuit(std::uint32_t num_wires,
                                           const std::vector<pauliprop::Wire>& one_wires,
                                           const std::vector<NativeGate>& gates) {
    using namespace pauliprop;
    BasicCircuit<Word> circuit{num_wires, BasisState::from_one_wires(num_wires, one_wires), {}};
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
            Word generator{num_wires};
            generator.set(wires.front(), rotation_pauli(name));
            circuit.gates.emplace_back(BasicPauliRotation<Word>{generator, angle});
        } else if (name == "MultiRZ" || name == "IsingXX" || name == "IsingYY" ||
                   name == "IsingZZ" || name.starts_with("PauliRot:")) {
            const auto generator = multiwire_generator<Word>(num_wires, name, wires);
            circuit.gates.emplace_back(BasicPauliRotation<Word>{generator, angle});
        } else {
            circuit.gates.emplace_back(CliffordOperation{clifford_gate(name), wires});
        }
    }
    return circuit;
}

template <typename Word = pauliprop::PropagationWord>
auto make_terms(const std::vector<NativeTerm>& observable, std::uint32_t num_wires) {
    using namespace pauliprop;
    std::vector<Term<Word>> terms;
    terms.reserve(observable.size());
    for (const auto& [word, coeff] : observable) {
        if (word.size() != num_wires) {
            throw std::invalid_argument("Observable word has the wrong wire count");
        }
        terms.push_back({Word::from_string(word), coeff});
    }
    return terms;
}

NativeStats pack_stats(const pauliprop::PropagationStats& stats) {
    return {stats.discarded_l1,    stats.discarded_l2_squared, stats.peak_terms,
            stats.generated_terms, stats.merged_terms,         stats.discarded_terms};
}

using NativeExecution = std::pair<std::vector<pauliprop::Scalar>, std::vector<NativeStats>>;

template <typename Word>
NativeExecution execute_forward(const pauliprop::BasicCircuit<Word>& circuit,
                                const std::vector<std::vector<NativeTerm>>& observables,
                                const pauliprop::PropagationOptions& options,
                                std::string_view storage, std::size_t threads,
                                bool record_statistics) {
    using namespace pauliprop;
    propagation_detail::validate_circuit(circuit, options);
    if (storage != "hash" && storage != "sorted") {
        throw std::invalid_argument("Unknown forward storage backend");
    }
    NativeExecution output;
    auto& [values, statistics] = output;
    values.resize(observables.size());
    if (record_statistics) {
        statistics.resize(observables.size());
    }
    for_ordered_workers(observables.size(), threads, [&](std::size_t index) {
        const auto observable = make_terms<Word>(observables[index], circuit.num_wires);
        const auto result =
            storage == "sorted"
                ? propagate_expectation<SortedPauliSum<Word>, Word>(circuit, observable, options)
                : propagate_expectation<HashPauliSum<Word>, Word>(circuit, observable, options);
        values[index] = result.expectation;
        if (record_statistics) {
            statistics[index] = pack_stats(result.stats);
        }
    });
    return output;
}

template <bool RecordStatistics>
auto execute_native(std::uint32_t num_wires, const std::vector<pauliprop::Wire>& one_wires,
                    const std::vector<NativeGate>& gates,
                    const std::vector<std::vector<NativeTerm>>& observables,
                    pauliprop::Scalar min_abs_coeff, std::optional<std::uint32_t> max_weight,
                    std::optional<std::size_t> max_terms,
                    std::optional<std::size_t> max_input_contributions, std::string_view storage,
                    std::size_t threads) {
    const pauliprop::PropagationOptions options{
        min_abs_coeff, max_weight, max_terms, max_input_contributions, std::nullopt,
    };
    const auto execute = [&]<std::size_t Limbs> {
        const auto circuit = make_circuit<pauliprop::PauliWord<Limbs>>(num_wires, one_wires, gates);
        return execute_forward(circuit, observables, options, storage, threads, RecordStatistics);
    };
    auto output = [&] {
        if (num_wires <= pauliprop::PauliWord<1>::capacity) {
            return execute.template operator()<1>();
        }
        if (num_wires <= pauliprop::PauliWord<2>::capacity) {
            return execute.template operator()<2>();
        }
        if (num_wires <= pauliprop::PauliWord<4>::capacity) {
            return execute.template operator()<4>();
        }
        return execute.template operator()<8>();
    }();
    if constexpr (RecordStatistics) {
        return output;
    } else {
        return std::move(output.first);
    }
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
    const std::optional<std::vector<pauliprop::Scalar>>& cotangents, std::size_t threads) {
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

    if (threads == 0) {
        throw std::invalid_argument("threads must be a positive integer");
    }

    NativeGradientResult output;
    auto& [values, derivatives, statistics, boundary, rewind_stats] = output;
    if (cotangents) {
        derivatives.emplace_back(slots.size(), 0.0);
    }
    const auto compute = [&](std::size_t index) {
        const auto observable = make_terms(observables[index], circuit.num_wires);
        return direction ? differentiate_jvp(circuit, observable, slots, *direction, options,
                                             gradient_options)
                         : differentiate(circuit, observable, slots, options, gradient_options);
    };
    const auto append = [&](GradientResult result) {
        values.push_back(result.expectation);
        statistics.push_back(pack_stats(result.stats));
        boundary.push_back(result.near_truncation_boundary);
        if (result.rewind_stats) {
            rewind_stats.push_back(pack_stats(*result.rewind_stats));
        }
    };
    if (cotangents) {
        // Accumulate VJP in measurement order with one live gradient row.
        for_ordered_workers(observables.size(), 1, [&](std::size_t index) {
            auto result = compute(index);
            for (std::size_t slot = 0; slot < slots.size(); ++slot) {
                auto& accumulated = derivatives.front()[slot];
                accumulated =
                    detail::checked_sum(accumulated, (*cotangents)[index] * result.gradient[slot]);
            }
            append(std::move(result));
        });
    } else {
        std::vector<GradientResult> per_measurement(observables.size());
        for_ordered_workers(observables.size(), threads,
                            [&](std::size_t index) { per_measurement[index] = compute(index); });
        for (auto& measurement : per_measurement) {
            derivatives.push_back(std::move(measurement.gradient));
            append(std::move(measurement));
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
    const auto bind_forward = [&module](const char* name, auto kernel, const char* doc) {
        module.def(name, kernel, doc, nb::arg("num_wires"), nb::arg("one_wires"), nb::arg("gates"),
                   nb::arg("observables"), nb::arg("min_abs_coeff"), nb::arg("max_weight").none(),
                   nb::arg("max_terms").none(), nb::arg("max_input_contributions").none(),
                   nb::arg("storage") = "hash", nb::arg("threads") = 1,
                   nb::call_guard<nb::gil_scoped_release>());
    };
    bind_forward("execute_native", &execute_native<false>,
                 "Execute analytic Pauli expectation values.");
    bind_forward(
        "execute_native_with_stats", &execute_native<true>,
        "Execute analytic expectations and return per-measurement propagation statistics.");
    module.def("differentiate_native", &differentiate_native,
               "Compute first-order derivatives of analytic expectations.", nb::arg("num_wires"),
               nb::arg("one_wires"), nb::arg("gates"), nb::arg("observables"), nb::arg("slots"),
               nb::arg("propagation_options"), nb::arg("semantics"), nb::arg("max_gradient_terms"),
               nb::arg("direction").none(), nb::arg("cotangents").none(), nb::arg("threads") = 1,
               nb::call_guard<nb::gil_scoped_release>());
}
// NOLINTEND(bugprone-signed-bitwise, performance-unnecessary-value-param,
// readability-identifier-length)
