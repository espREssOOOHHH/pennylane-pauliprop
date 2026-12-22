#include <pauliprop/detail/ordered_workers.hpp>
#include <pauliprop/differentiation/gradient.hpp>
#include <pauliprop/differentiation/input_vjp.hpp>
#include <pauliprop/propagation/propagator.hpp>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/string_view.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory_resource>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace {
using NativeGate = std::tuple<std::string, std::vector<pauliprop::Wire>, pauliprop::Scalar>;
using NativeTerm = std::pair<std::string, pauliprop::Scalar>;
using NativeStats = std::tuple<pauliprop::Scalar, pauliprop::Scalar, std::size_t, std::size_t,
                               std::size_t, std::size_t>;

bool has_resource_field(std::string_view message, const char* key) {
    const std::string_view expected{key};
    // Diagnostic values are whitespace-free tokens. Compare the complete key before '='
    // rather than a substring such as " key=", so a suffix cannot produce a false match.
    // The field contract uses lowercase ASCII keys; uppercase characters are not tracked.
    const auto is_key_character = [](char character) {
        if (character >= 'a' && character <= 'z') {
            return true;
        }
        if (character >= '0' && character <= '9') {
            return true;
        }
        return character == '_';
    };
    for (auto equals = message.find('='); equals != std::string_view::npos;
         equals = message.find('=', equals + 1)) {
        auto start = equals;
        while (start > 0) {
            const auto character = message[start - 1];
            if (!is_key_character(character)) {
                break;
            }
            --start;
        }
        if (message.substr(start, equals - start) == expected) {
            return true;
        }
    }
    return false;
}

template <typename Value>
std::string append_resource_field(std::string message, std::string_view key, const Value& value) {
    const std::string key_text{key};
    if (has_resource_field(message, key_text.c_str())) {
        // Keep the first value: a diagnostic annotation must never replace the original failure.
        return message;
    }
    message += ' ';
    message += key;
    message += '=';
    if constexpr (std::is_convertible_v<Value, std::string_view>) {
        message += std::string_view(value);
    } else {
        message += std::to_string(value);
    }
    return message;
}

template <typename Work> decltype(auto) with_measurement_context(std::size_t index, Work&& work) {
    try {
        return std::forward<Work>(work)();
    } catch (const pauliprop::ResourceLimitError& error) {
        throw pauliprop::ResourceLimitError(
            append_resource_field(error.what(), "measurement_index", index));
    }
}

[[noreturn]] void rethrow_with_tape_context(const pauliprop::ResourceLimitError& error,
                                            std::size_t tape_index,
                                            std::optional<std::size_t> peak_bytes) {
    auto message = std::string(error.what());
    if (!has_resource_field(message, "measurement_index")) {
        message = append_resource_field(std::move(message), "measurement_index", "unavailable");
    }
    message = append_resource_field(std::move(message), "tape_index", tape_index);
    if (peak_bytes) {
        message = append_resource_field(std::move(message), "peak_workspace_bytes", *peak_bytes);
    } else {
        message = append_resource_field(std::move(message), "peak_workspace_bytes", "unavailable");
    }
    throw pauliprop::ResourceLimitError(message);
}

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

std::optional<pauliprop::NoiseChannel> noise_channel(std::string_view name) {
    using pauliprop::NoiseChannel;
    static constexpr std::array names{
        std::pair{std::string_view{"DepolarizingChannel"}, NoiseChannel::Depolarizing},
        std::pair{std::string_view{"AmplitudeDamping"}, NoiseChannel::AmplitudeDamping},
        std::pair{std::string_view{"BitFlip"}, NoiseChannel::BitFlip},
        std::pair{std::string_view{"PhaseFlip"}, NoiseChannel::PhaseFlip},
        std::pair{std::string_view{"PhaseDamping"}, NoiseChannel::PhaseDamping},
    };
    for (const auto& [label, channel] : names) {
        if (name == label) {
            return channel;
        }
    }
    return std::nullopt;
}

pauliprop::CorrelatedXXFlip correlated_xx_flip(std::span<const pauliprop::Wire> wires,
                                               pauliprop::Scalar probability) {
    if (wires.size() != 2) {
        throw std::invalid_argument("Correlated XX flip requires two wires");
    }
    return {{wires[0], wires[1]}, probability};
}

void prepare_prefix(pauliprop::BasisState& state, const std::vector<NativeGate>& gates,
                    std::size_t prefix) {
    if (prefix > gates.size()) {
        throw std::invalid_argument("Invalid product prefix length");
    }
    for (std::size_t i = 0; i < prefix; ++i) {
        const auto& [name, wires, angle] = gates[i];
        if (wires.size() != 1 || (name != "Hadamard" && name != "RY")) {
            throw std::invalid_argument("Invalid product prefix gate");
        }
        state.prepare(wires.front(), name == "Hadamard", angle);
    }
}

template <typename Word = pauliprop::PropagationWord>
pauliprop::BasicCircuit<Word>
make_circuit(std::uint32_t num_wires, const std::vector<pauliprop::Wire>& one_wires,
             const std::vector<NativeGate>& gates, std::size_t prefix) {
    using namespace pauliprop;
    BasicCircuit<Word> circuit{num_wires, BasisState::from_one_wires(num_wires, one_wires), {}};
    prepare_prefix(circuit.initial_state, gates, prefix);
    circuit.gates.reserve(gates.size() - prefix);
    for (const auto& [name, wires, parameter] : std::span{gates}.subspan(prefix)) {
        if (!std::isfinite(parameter)) {
            throw std::invalid_argument("Native operation parameter must be finite");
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
            circuit.gates.emplace_back(BasicPauliRotation<Word>{generator, parameter});
        } else if (name == "MultiRZ" || name == "IsingXX" || name == "IsingYY" ||
                   name == "IsingZZ" || name.starts_with("PauliRot:")) {
            const auto generator = multiwire_generator<Word>(num_wires, name, wires);
            circuit.gates.emplace_back(BasicPauliRotation<Word>{generator, parameter});
        } else if (name == "CorrelatedXXFlip") {
            circuit.gates.emplace_back(correlated_xx_flip(wires, parameter));
        } else if (const auto channel = noise_channel(name)) {
            if (wires.size() != 1) {
                throw std::invalid_argument("Noise channel requires one wire");
            }
            circuit.gates.emplace_back(SingleWireChannel{wires.front(), *channel, parameter});
        } else {
            circuit.gates.emplace_back(CliffordOperation{clifford_gate(name), wires});
        }
    }
    return circuit;
}

template <typename Word = pauliprop::PropagationWord>
auto make_terms(const std::vector<NativeTerm>& observable, std::uint32_t num_wires,
                const pauliprop::PropagationOptions& options, std::pmr::memory_resource* memory) {
    using namespace pauliprop;
    propagation_detail::check_input_contribution_limit(observable.size(), options);
    std::pmr::vector<Term<Word>> terms{memory};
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

using NativeExecution =
    std::tuple<std::vector<pauliprop::Scalar>, std::vector<NativeStats>, std::size_t>;

template <typename Work> auto dispatch_width(std::uint32_t wires, const Work& work) {
    using namespace pauliprop;
    if (wires <= PauliWord<1>::capacity) {
        return work.template operator()<PauliWord<1>>();
    }
    if (wires <= PauliWord<2>::capacity) {
        return work.template operator()<PauliWord<2>>();
    }
    if (wires <= PauliWord<4>::capacity) {
        return work.template operator()<PauliWord<4>>();
    }
    return work.template operator()<PauliWord<8>>();
}

template <typename Word>
NativeExecution execute_forward(const pauliprop::BasicCircuit<Word>& circuit,
                                const std::vector<std::vector<NativeTerm>>& observables,
                                const pauliprop::PropagationOptions& options,
                                std::string_view storage, std::size_t threads,
                                bool record_statistics, std::pmr::memory_resource* memory) {
    using namespace pauliprop;
    propagation_detail::validate_circuit(circuit, options);
    if (storage != "hash" && storage != "sorted") {
        throw std::invalid_argument("Unknown forward storage backend");
    }
    NativeExecution output;
    auto& [values, statistics, peak] = output;
    const auto gate_threads = observables.size() == 1 ? threads : 1;
    values.resize(observables.size());
    if (record_statistics) {
        statistics.resize(observables.size());
    }
    for_ordered_workers(
        observables.size(), threads,
        [&](std::size_t index) {
            with_measurement_context(index, [&] {
                const auto observable =
                    make_terms<Word>(observables[index], circuit.num_wires, options, memory);
                const auto result =
                    storage == "sorted"
                        ? propagation_detail::expectation_in_workspace<SortedPauliSum<Word>, Word>(
                              circuit, observable, options, memory, gate_threads)
                        : propagation_detail::expectation_in_workspace<HashPauliSum<Word>, Word>(
                              circuit, observable, options, memory, gate_threads);
                values[index] = result.expectation;
                if (record_statistics) {
                    statistics[index] = pack_stats(result.stats);
                }
            });
        },
        memory);
    return output;
}

template <bool RecordStatistics>
auto execute_native(std::uint32_t num_wires, const std::vector<pauliprop::Wire>& one_wires,
                    const std::vector<NativeGate>& gates,
                    const std::vector<std::vector<NativeTerm>>& observables,
                    pauliprop::Scalar min_abs_coeff, std::optional<std::uint32_t> max_weight,
                    std::optional<std::size_t> max_terms,
                    std::optional<std::size_t> max_input_contributions, std::string_view storage,
                    std::size_t threads, std::optional<std::size_t> max_workspace_bytes,
                    // The public serialized prefix argument must directly precede the trailing
                    // diagnostic tape index; both are size_t binding parameters.
                    // NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
                    std::size_t prefix, std::size_t tape_index) {
    if (prefix != 0U && (min_abs_coeff != 0 || max_weight)) {
        throw std::invalid_argument("Product prefix requires exact propagation");
    }
    const pauliprop::PropagationOptions options{
        min_abs_coeff, max_weight, max_terms, max_input_contributions, max_workspace_bytes,
    };
    pauliprop::WorkspaceResource workspace{max_workspace_bytes};
    const bool track_workspace = max_workspace_bytes.has_value() || RecordStatistics;
    auto* memory = track_workspace ? &workspace : std::pmr::get_default_resource();
    try {
        auto output = dispatch_width(num_wires, [&]<typename Word> {
            const auto circuit = make_circuit<Word>(num_wires, one_wires, gates, prefix);
            return execute_forward(circuit, observables, options, storage, threads,
                                   RecordStatistics, memory);
        });
        if constexpr (RecordStatistics) {
            std::get<2>(output) = workspace.peak_bytes();
            return output;
        } else {
            return std::move(std::get<0>(output));
        }
    } catch (const pauliprop::ResourceLimitError& error) {
        const auto peak = track_workspace ? std::optional{workspace.peak_bytes()} : std::nullopt;
        rethrow_with_tape_context(error, tape_index, peak);
    }
}

using NativePropagationOptions = std::tuple<pauliprop::Scalar, std::optional<std::uint32_t>,
                                            std::optional<std::size_t>, std::optional<std::size_t>>;
using NativeGradientResult =
    std::tuple<std::vector<pauliprop::Scalar>, std::vector<std::vector<pauliprop::Scalar>>,
               std::vector<NativeStats>, std::vector<bool>, std::vector<NativeStats>, std::size_t,
               std::size_t>;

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

template <typename Word>
NativeGradientResult
execute_gradient(const pauliprop::BasicCircuit<Word>& circuit,
                 const std::vector<std::vector<NativeTerm>>& observables,
                 std::span<const std::size_t> slots, const pauliprop::PropagationOptions& options,
                 const pauliprop::GradientOptions& gradient_options,
                 const std::optional<std::vector<pauliprop::Scalar>>& direction,
                 const std::optional<std::vector<pauliprop::Scalar>>& cotangents,
                 std::size_t threads, std::pmr::memory_resource* memory) {
    using namespace pauliprop;
    gradient_detail::validate_gradient(circuit, options, gradient_options, direction.has_value());
    gradient_detail::validate_slots(circuit, slots);
    NativeGradientResult output;
    auto& [values, derivatives, statistics, boundary, rewind_stats, peak, recomputed] = output;
    if (cotangents) {
        derivatives.emplace_back(slots.size(), 0.0);
    }
    const auto compute = [&](std::size_t index) {
        return with_measurement_context(index, [&] {
            const auto observable =
                make_terms<Word>(observables[index], circuit.num_wires, options, memory);
            return direction ? gradient_detail::jvp_in_workspace<Word>(circuit, observable, slots,
                                                                       *direction, options,
                                                                       gradient_options, memory)
                             : gradient_detail::differentiate_in_workspace<Word>(
                                   circuit, observable, slots, options, gradient_options, memory);
        });
    };
    worker_detail::compute_ordered_windows(
        observables.size(), threads, memory, compute, [&](std::size_t index, const auto& result) {
            values.push_back(result.expectation);
            statistics.push_back(pack_stats(result.stats));
            boundary.push_back(result.near_truncation_boundary);
            recomputed = propagation_detail::checked_count_add(recomputed, result.recomputed_steps);
            if (result.rewind_stats) {
                rewind_stats.push_back(pack_stats(*result.rewind_stats));
            }
            if (cotangents) {
                for (std::size_t slot = 0; slot < slots.size(); ++slot) {
                    auto& accumulated = derivatives.front()[slot];
                    accumulated = detail::checked_sum(accumulated,
                                                      (*cotangents)[index] * result.gradient[slot]);
                }
            } else {
                derivatives.emplace_back(result.gradient.begin(), result.gradient.end());
            }
        });
    return output;
}

NativeGradientResult differentiate_native(
    std::uint32_t num_wires, const std::vector<pauliprop::Wire>& one_wires,
    const std::vector<NativeGate>& gates, const std::vector<std::vector<NativeTerm>>& observables,
    const std::vector<std::size_t>& slots, const NativePropagationOptions& propagation_options,
    std::string_view semantics, std::size_t max_gradient_terms,
    const std::optional<std::vector<pauliprop::Scalar>>& direction,
    const std::optional<std::vector<pauliprop::Scalar>>& cotangents, std::size_t threads,
    std::optional<std::size_t> max_workspace_bytes, bool track_workspace,
    // The public serialized prefix argument must directly precede the trailing
    // diagnostic tape index; both are size_t binding parameters.
    // NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
    std::optional<std::size_t> checkpoint_interval, std::size_t prefix, std::size_t tape_index) {
    using namespace pauliprop;
    if (threads == 0) {
        throw std::invalid_argument("threads must be a positive integer");
    }
    if (direction && cotangents) {
        throw std::invalid_argument("Specify only one derivative product");
    }
    validate_product(direction, slots.size(), "Tangent shape must match trainable parameters");
    validate_product(cotangents, observables.size(),
                     "Cotangent shape must match expectation measurements");

    const auto& [threshold, weight, terms, contributions] = propagation_options;
    if ((prefix != 0U) && (threshold != 0 || weight || semantics != "exact")) {
        throw std::invalid_argument("Product prefix requires exact differentiation");
    }
    const PropagationOptions options{threshold, weight, terms, contributions, max_workspace_bytes};
    GradientOptions gradient_options{
        GradientSemantics::Exact,
        max_gradient_terms,
        checkpoint_interval,
    };
    if (semantics == "local_truncated") {
        gradient_options.semantics = GradientSemantics::LocalTruncated;
    } else if (semantics == "approximate_rewind") {
        gradient_options.semantics = GradientSemantics::ApproximateRewind;
    } else if (semantics != "exact") {
        throw std::invalid_argument("Unknown gradient semantics");
    }
    WorkspaceResource workspace{max_workspace_bytes};
    const bool track_workspace_active = max_workspace_bytes.has_value() || track_workspace;
    auto* memory = track_workspace_active ? &workspace : std::pmr::get_default_resource();
    try {
        auto output = dispatch_width(num_wires, [&]<typename Word> {
            const auto circuit = make_circuit<Word>(num_wires, one_wires, gates, prefix);
            return execute_gradient(circuit, observables, slots, options, gradient_options,
                                    direction, cotangents, threads, memory);
        });
        std::get<5>(output) = workspace.peak_bytes();
        return output;
    } catch (const ResourceLimitError& error) {
        const auto peak =
            track_workspace_active ? std::optional{workspace.peak_bytes()} : std::nullopt;
        rethrow_with_tape_context(error, tape_index, peak);
    }
}
using Matrix = std::vector<std::vector<pauliprop::Scalar>>;
using Local = std::array<pauliprop::Scalar, 2>;

void validate_matrix(const Matrix& data, std::pair<std::size_t, std::size_t> shape) {
    const auto [rows, columns] = shape;
    if (rows == 0 || data.size() != rows) {
        throw std::invalid_argument("Invalid batch size");
    }
    for (const auto& row : data) {
        if (row.size() != columns) {
            throw std::invalid_argument("Invalid batch width");
        }
        for (const auto value : row) {
            pauliprop::detail::check_coefficient(value);
        }
    }
}

// Limit regrouping error before accumulating across samples and measurements.
void validate_weight_range(const Matrix& weights) {
    double smallest = 0;
    double largest = 0;
    for (const auto& row : weights) {
        for (const auto value : row) {
            const auto magnitude = std::abs(value);
            largest = std::max(largest, magnitude);
            if (magnitude > 0 && (smallest == 0 || magnitude < smallest)) {
                smallest = magnitude;
            }
        }
    }
    if (std::ldexp(largest, -40) > smallest) {
        throw std::invalid_argument("Shared cotangent dynamic range exceeds 2^40");
    }
}

auto prepare_batch(const Matrix& angles, bool hadamard, std::pmr::memory_resource* memory) {
    const auto width = angles.front().size();
    std::pmr::vector<Local> states{memory};
    if (width == 0 || angles.size() > states.max_size() / width) {
        throw std::length_error("Invalid shared feature dimensions");
    }
    states.reserve(width * angles.size());
    for (const auto& sample : angles) {
        for (const auto angle : sample) {
            const auto sine = std::sin(angle);
            const auto cosine = std::cos(angle);
            states.push_back(hadamard ? Local{cosine, -sine} : Local{sine, cosine});
        }
    }
    return states;
}

enum class SharedMode : std::uint8_t { Legacy, Input, Joint };
struct SharedRow {
    pauliprop::gradient_detail::WorkingGradient weight;
    std::pmr::vector<pauliprop::Scalar> input;
};

template <SharedMode Mode, typename Word>
SharedRow
compute_shared(const pauliprop::BasicCircuit<Word>& circuit,
               const std::vector<NativeTerm>& measurement, const std::vector<std::size_t>& slots,
               const std::optional<Matrix>& weights, const pauliprop::PropagationOptions& options,
               const pauliprop::GradientOptions& gradient, std::span<const Local> states,
               Matrix& output, std::size_t index, std::pmr::memory_resource* memory) {
    using namespace pauliprop;
    const auto width = circuit.num_wires;
    const auto observable = make_terms<Word>(measurement, width, options, memory);
    std::pmr::vector<Scalar> input{memory};
    const auto terminal = [&](std::span<const Term<Word>> terms) {
        if constexpr (Mode != SharedMode::Legacy) {
            input.resize(states.size());
            std::pmr::vector<Scalar> column{memory};
            column.reserve(weights->size());
            for (const auto& row : *weights) {
                column.push_back(row[index]);
            }
            gradient_detail::contract_input<Word>(terms, states, input, width, column, memory);
        }
    };
    if (weights && Mode != SharedMode::Input) {
        const auto seed = [&](const Word& word) {
            gradient_detail::ScaledProduct total{0.0};
            for (std::size_t row = 0; row < weights->size(); ++row) {
                gradient_detail::ScaledProduct product;
                product.multiply((*weights)[row][index]);
                propagation_detail::multiply_local(word, states.subspan(row * width, width),
                                                   product);
                total.accumulate(product);
            }
            return total;
        };
        auto result = gradient_detail::cached_reverse<Word, gradient_detail::ScaledDual<Word>>(
            circuit, observable, slots, options, gradient, memory, seed, terminal);
        return {std::move(result), std::move(input)};
    }
    auto [sum, statistics] = propagation_detail::propagate_sum<HashPauliSum<Word>, Word>(
        circuit, observable, options, memory, 1);
    const auto snapshot = sum.workspace_snapshot(memory);
    if constexpr (Mode == SharedMode::Input) {
        terminal(snapshot);
    } else {
        for (std::size_t row = 0; row < output.size(); ++row) {
            Scalar value = 0;
            for (const auto& term : snapshot) {
                value = detail::checked_sum(
                    value, propagation_detail::product_overlap(
                               term.word, states.subspan(row * width, width), term.coeff, false));
            }
            output[row][index] = value;
        }
    }
    return {{0., std::pmr::vector<Scalar>{memory}, statistics, false}, std::move(input)};
}

template <SharedMode Mode>
auto shared_native(std::uint32_t width, const std::vector<NativeGate>& gates,
                   const std::vector<std::vector<NativeTerm>>& observables,
                   const std::vector<std::size_t>& slots, const Matrix& angles, bool hadamard,
                   const std::optional<Matrix>& weights, const NativePropagationOptions& limits,
                   const std::tuple<std::size_t, std::size_t, std::optional<std::size_t>,
                                    std::optional<std::size_t>>& resources) {
    const auto& [budget, threads, cap, interval] = resources;
    using namespace pauliprop;
    const auto& [threshold, weight, terms, contributions] = limits;
    if (threshold != 0 || weight || threads == 0 || observables.empty()) {
        throw std::invalid_argument("Invalid shared options");
    }
    validate_matrix(angles, {angles.size(), width});
    if (weights) {
        validate_matrix(*weights, {angles.size(), observables.size()});
        validate_weight_range(*weights);
    }
    WorkspaceResource workspace{cap};
    const PropagationOptions options{threshold, weight, terms, contributions, cap};
    const GradientOptions gradient{GradientSemantics::Exact, budget, interval};
    Matrix output;
    if constexpr (Mode != SharedMode::Legacy) {
        if (!weights) {
            throw std::invalid_argument("Missing cotangents");
        }
        output.resize(angles.size(), std::vector<Scalar>(width));
    } else if (!weights) {
        output.resize(angles.size(), std::vector<Scalar>(observables.size()));
    }
    std::vector<Scalar> vjp(slots.size());
    std::vector<NativeStats> stats;
    std::size_t replay = 0;
    try {
        dispatch_width(width, [&]<typename Word> {
            const auto circuit = make_circuit<Word>(width, {}, gates, 0);
            gradient_detail::validate_gradient(circuit, options, gradient, false);
            gradient_detail::validate_slots(circuit, slots);
            const auto states = prepare_batch(angles, hadamard, &workspace);
            const auto compute = [&](std::size_t index) {
                return with_measurement_context(index, [&] {
                    return compute_shared<Mode>(circuit, observables[index], slots, weights,
                                                options, gradient, states, output, index,
                                                &workspace);
                });
            };
            worker_detail::compute_ordered_windows(
                observables.size(), threads, &workspace, compute,
                [&](std::size_t, const SharedRow& row) {
                    const auto& result = row.weight;
                    for (std::size_t i = 0; i < row.input.size(); ++i) {
                        auto& target = output[i / width][i % width];
                        target = detail::checked_sum(target, row.input[i]);
                    }

                    stats.push_back(pack_stats(result.stats));
                    replay = propagation_detail::checked_count_add(replay, result.recomputed_steps);
                    for (std::size_t j = 0; j < result.gradient.size(); ++j) {
                        vjp[j] = detail::checked_sum(vjp[j], result.gradient[j]);
                    }
                });
        });
    } catch (const ResourceLimitError& error) {
        rethrow_with_tape_context(error, 0, workspace.peak_bytes());
    }
    return std::make_tuple(std::move(output), std::move(vjp), std::move(stats),
                           workspace.peak_bytes(), replay);
}

} // namespace

namespace nb = nanobind;

// nanobind generates ABI and callback code inside this macro.
// NOLINTBEGIN(bugprone-signed-bitwise, performance-unnecessary-value-param,
// readability-identifier-length)
NB_MODULE(_core, module) {
    nb::exception<pauliprop::ResourceLimitError> resource_limit_error(module, "ResourceLimitError",
                                                                      PyExc_RuntimeError);
    module.def("shared_native", &shared_native<SharedMode::Legacy>,
               nb::call_guard<nb::gil_scoped_release>());
    module.def("shared_input_native", &shared_native<SharedMode::Input>,
               nb::call_guard<nb::gil_scoped_release>());
    module.def("shared_joint_native", &shared_native<SharedMode::Joint>,
               nb::call_guard<nb::gil_scoped_release>());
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
                   nb::arg("max_workspace_bytes").none() = nb::none(),
                   nb::arg("product_prefix") = 0, nb::arg("tape_index") = 0,
                   nb::call_guard<nb::gil_scoped_release>());
    };
    bind_forward("execute_native", &execute_native<false>,
                 "Execute analytic Pauli expectation values.");
    bind_forward(
        "execute_native_with_stats", &execute_native<true>,
        "Execute analytic expectations and return per-measurement propagation statistics.");
    module.def("differentiate_native", &differentiate_native,
               "Compute derivatives. Slots index the suffix after product_prefix gates; "
               "track_workspace enables peak accounting when no workspace cap is set.",
               nb::arg("num_wires"), nb::arg("one_wires"), nb::arg("gates"), nb::arg("observables"),
               nb::arg("slots"), nb::arg("propagation_options"), nb::arg("semantics"),
               nb::arg("max_gradient_terms"), nb::arg("direction").none(),
               nb::arg("cotangents").none(), nb::arg("threads") = 1,
               nb::arg("max_workspace_bytes").none() = nb::none(),
               nb::arg("track_workspace") = false,
               nb::arg("checkpoint_interval").none() = nb::none(), nb::arg("product_prefix") = 0,
               nb::arg("tape_index") = 0, nb::call_guard<nb::gil_scoped_release>());
}
// NOLINTEND(bugprone-signed-bitwise, performance-unnecessary-value-param,
// readability-identifier-length)
