#ifndef PENNYLANE_PAULIPROP_PROPAGATION_PROPAGATOR_HPP
#define PENNYLANE_PAULIPROP_PROPAGATION_PROPAGATOR_HPP

#include <pauliprop/detail/ordered_workers.hpp>
#include <pauliprop/kernels/clifford.hpp>
#include <pauliprop/kernels/correlated_xx_flip.hpp>
#include <pauliprop/kernels/pauli_rotation.hpp>
#include <pauliprop/kernels/single_wire_channel.hpp>
#include <pauliprop/storage/pauli_sum.hpp>
#include <pauliprop/storage/workspace.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory_resource>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace pauliprop {

using PropagationWord = PauliWord<8>;

class BasisState {
  public:
    using Mask = PropagationWord::Mask;

    explicit BasisState(std::uint32_t num_wires) : num_wires_{num_wires} {
        if (num_wires == 0 || num_wires > PropagationWord::capacity) {
            throw std::invalid_argument("BasisState wire count must be between 1 and 512");
        }
    }

    [[nodiscard]] static BasisState zero(std::uint32_t num_wires) { return BasisState{num_wires}; }

    [[nodiscard]] static BasisState from_one_wires(std::uint32_t num_wires,
                                                   std::span<const Wire> one_wires) {
        BasisState state{num_wires};
        for (const auto wire : one_wires) {
            if (wire >= num_wires) {
                throw std::out_of_range("BasisState wire index is out of range");
            }
            const auto bit = std::uint64_t{1} << (wire % 64);
            auto& limb = state.bits_[wire / 64];
            if ((limb & bit) != 0) {
                throw std::invalid_argument("BasisState one wires must be unique");
            }
            limb |= bit;
        }
        return state;
    }

    [[nodiscard]] std::uint32_t num_wires() const noexcept { return num_wires_; }
    // Owned, bounded circuit input. Only real H/RY preparations are supported.
    void prepare(Wire wire, bool hadamard, Scalar angle) {
        if (wire >= num_wires_ || !std::isfinite(angle)) {
            throw std::invalid_argument("Invalid product preparation");
        }
        if (local_.empty()) {
            local_.resize(num_wires_);
            for (std::size_t i = 0; i < num_wires_; ++i) {
                local_[i] = {0.0, (((bits_[i / 64] >> (i % 64)) & 1U) != 0U) ? -1.0 : 1.0};
            }
        }
        auto& [axis_x, axis_z] = local_[wire];
        if (hadamard) {
            std::swap(axis_x, axis_z);
            return;
        }
        const auto cosine = std::cos(angle);
        const auto sine = std::sin(angle);
        local_[wire] = {(cosine * axis_x) + (sine * axis_z), (cosine * axis_z) - (sine * axis_x)};
    }
    [[nodiscard]] const auto& local() const noexcept { return local_; }
    [[nodiscard]] const Mask& bits() const noexcept { return bits_; }

  private:
    std::uint32_t num_wires_;
    Mask bits_{};
    std::vector<std::array<Scalar, 2>> local_;
};

struct CliffordOperation {
    CliffordGate gate;
    std::vector<Wire> wires;
};

template <typename Word> struct BasicPauliRotation {
    Word generator;
    Scalar angle;
};

struct IdentityOperation {};
struct GlobalPhaseOperation {};
template <typename Word>
using BasicOperation = std::variant<CliffordOperation, BasicPauliRotation<Word>, IdentityOperation,
                                    GlobalPhaseOperation, SingleWireChannel, CorrelatedXXFlip>;

template <typename Word> struct BasicCircuit {
    std::uint32_t num_wires;
    BasisState initial_state;
    std::vector<BasicOperation<Word>> gates;
};

using PauliRotationOperation = BasicPauliRotation<PropagationWord>;
using Operation = BasicOperation<PropagationWord>;
using Circuit = BasicCircuit<PropagationWord>;

struct PropagationOptions {
    Scalar min_abs_coeff = 0.0;
    std::optional<std::uint32_t> max_weight;
    // Canonical initial terms and nonzero pre-merge candidates per gate.
    std::optional<std::size_t> max_terms;
    // Raw observable entries, including duplicates and cancelling contributions.
    std::optional<std::size_t> max_input_contributions;
    // Native live scratch allocation limit, in bytes.
    std::optional<std::size_t> max_workspace_bytes;
};

struct PropagationStats {
    // Sum over each post-merge coefficient discarded at every gate.
    Scalar discarded_l1 = 0.0;
    Scalar discarded_l2_squared = 0.0;
    // Maximum canonical term count before per-gate truncation.
    std::size_t peak_terms = 0;
    // Nonzero candidates produced over the full reverse propagation.
    std::size_t generated_terms = 0;
    // Candidates removed by equal-word merging, including exact cancellation.
    std::size_t merged_terms = 0;
    // Canonical terms removed by the configured truncation policy.
    std::size_t discarded_terms = 0;
};

struct PropagationResult {
    std::vector<Term<PropagationWord>> terms;
    Scalar expectation;
    PropagationStats stats;
};

namespace propagation_detail {

struct PropagationPosition {
    std::size_t gate_index;
    std::optional<std::size_t> reverse_index;
    std::size_t gates;
};

struct TermLimitContext {
    std::size_t current_terms = 0;
    std::size_t peak_terms = 0;
    std::size_t generated_terms = 0;
    std::optional<PropagationPosition> position = std::nullopt;
};

[[nodiscard]] inline std::size_t checked_count_add(std::size_t lhs, std::size_t rhs) {
    if (rhs > std::numeric_limits<std::size_t>::max() - lhs) {
        throw ResourceLimitError("Propagation term counter overflowed");
    }
    return lhs + rhs;
}

[[nodiscard]] inline std::size_t checked_byte_size(std::size_t count, std::size_t item_size) {
    if (item_size != 0 && count > std::numeric_limits<std::size_t>::max() / item_size) {
        throw ResourceLimitError("Propagation workspace byte count overflowed");
    }
    return count * item_size;
}

inline void validate_options(const PropagationOptions& options) {
    if (!std::isfinite(options.min_abs_coeff) || options.min_abs_coeff < 0.0) {
        throw std::invalid_argument("min_abs_coeff must be finite and non-negative");
    }
}

template <typename Word>
inline void validate_operation(const BasicOperation<Word>& operation, std::uint32_t num_wires) {
    std::visit(
        [num_wires](const auto& item) {
            using Item = std::decay_t<decltype(item)>;
            if constexpr (std::is_same_v<Item, CliffordOperation>) {
                const Word identity{num_wires};
                static_cast<void>(apply_clifford(identity, item.gate, item.wires));
            } else if constexpr (std::is_same_v<Item, BasicPauliRotation<Word>>) {
                if (item.generator.num_wires() != num_wires) {
                    throw std::invalid_argument(
                        "Pauli rotation generator has the wrong wire count");
                }
                if (!std::isfinite(item.angle)) {
                    throw std::invalid_argument("Pauli rotation angle must be finite");
                }
            } else if constexpr (std::is_same_v<Item, SingleWireChannel>) {
                if (item.wire() >= num_wires) {
                    throw std::invalid_argument("Noise channel wire index is out of range");
                }
            } else if constexpr (std::is_same_v<Item, CorrelatedXXFlip>) {
                const auto& wires = item.wires();
                if (wires[0] >= num_wires || wires[1] >= num_wires) {
                    throw std::invalid_argument("Noise channel wire index is out of range");
                }
            }
        },
        operation);
}

template <typename Word>
inline void validate_circuit(const BasicCircuit<Word>& circuit, const PropagationOptions& options) {
    if (circuit.num_wires == 0 || circuit.num_wires > Word::capacity ||
        circuit.initial_state.num_wires() != circuit.num_wires) {
        throw std::invalid_argument(
            "Circuit and initial-state wire counts must match and be valid");
    }
    validate_options(options);
    for (const auto& operation : circuit.gates) {
        validate_operation(operation, circuit.num_wires);
    }
}

template <typename Word>
[[nodiscard]] inline bool is_noop(const BasicOperation<Word>& operation) noexcept {
    return std::holds_alternative<IdentityOperation>(operation) ||
           std::holds_alternative<GlobalPhaseOperation>(operation);
}

template <typename Channel, typename Word>
[[nodiscard]] inline std::size_t count_noise_branches(const Channel& channel,
                                                      std::span<const Term<Word>> terms) {
    std::size_t result = 0;
    for (const auto& item : terms) {
        channel.visit_expansion(item, [&](const auto& branch) {
            if (branch.coeff != 0.0) {
                result = checked_count_add(result, 1);
            }
        });
    }
    return result;
}

template <typename Word>
[[nodiscard]] inline std::size_t expanded_count(const BasicOperation<Word>& operation,
                                                std::span<const Term<Word>> terms,
                                                const std::optional<std::array<Scalar, 2>>& trig) {
    if (std::holds_alternative<BasicPauliRotation<Word>>(operation)) {
        const auto& rotation = std::get<BasicPauliRotation<Word>>(operation);
        std::size_t result = 0;
        for (const auto& item : terms) {
            std::size_t branches = 1;
            if (!commutes(item.word, rotation.generator)) {
                if (!trig) {
                    throw std::logic_error("Pauli rotation trigonometric values were not prepared");
                }
                const auto& coefficients = *trig;
                const auto original = item.coeff * coefficients[0];
                const auto partner = item.coeff * coefficients[1];
                if (!std::isfinite(original) || !std::isfinite(partner)) {
                    throw std::overflow_error("Pauli rotation coefficient overflowed");
                }
                branches = static_cast<std::size_t>(original != 0.0) +
                           static_cast<std::size_t>(partner != 0.0);
            }
            result = checked_count_add(result, branches);
        }
        return result;
    }
    if (const auto* channel = std::get_if<SingleWireChannel>(&operation)) {
        return count_noise_branches(*channel, terms);
    }
    if (const auto* channel = std::get_if<CorrelatedXXFlip>(&operation)) {
        return count_noise_branches(*channel, terms);
    }
    return terms.size();
}

inline void update_counter(std::size_t& target, std::size_t increment, const char* label) {
    try {
        target = checked_count_add(target, increment);
    } catch (const ResourceLimitError&) {
        throw ResourceLimitError(std::string("Propagation ") + label + " counter overflowed");
    }
}

inline void check_term_limit(std::size_t count, const PropagationOptions& options,
                             const TermLimitContext& context) {
    if (options.max_terms && count > *options.max_terms) {
        std::string message =
            "Propagation exceeded max_terms before expansion: candidates=" + std::to_string(count) +
            " limit=" + std::to_string(*options.max_terms);
        if (context.position) {
            message += " gate_index=" + std::to_string(context.position->gate_index);
            if (context.position->reverse_index) {
                message += " reverse_index=" + std::to_string(*context.position->reverse_index);
            }
            message += " gates=" + std::to_string(context.position->gates);
        } else {
            message += " stage=initial";
        }
        message += " current_terms=" + std::to_string(context.current_terms) +
                   " peak_terms=" + std::to_string(context.peak_terms) +
                   " generated_terms=" + std::to_string(context.generated_terms);
        throw ResourceLimitError(message);
    }
}

inline void check_input_contribution_limit(std::size_t count, const PropagationOptions& options) {
    if (options.max_input_contributions && count > *options.max_input_contributions) {
        throw ResourceLimitError(
            "Observable exceeded max_input_contributions: contributions=" + std::to_string(count) +
            " limit=" + std::to_string(*options.max_input_contributions));
    }
}

using RotationTrig = std::optional<std::array<Scalar, 2>>;

template <typename Word>
[[nodiscard]] inline RotationTrig prepare_trig(const BasicOperation<Word>& operation) {
    if (const auto* rotation = std::get_if<BasicPauliRotation<Word>>(&operation)) {
        return std::array<Scalar, 2>{std::cos(rotation->angle), std::sin(rotation->angle)};
    }
    return std::nullopt;
}

template <typename Word, typename Emit>
void visit_expansion(const BasicOperation<Word>& operation, const Term<Word>& term,
                     const RotationTrig& rotation_trig, Emit&& emit, bool inverse = false) {
    std::visit(
        [&](const auto& item) {
            using Item = std::decay_t<decltype(item)>;
            if constexpr (std::is_same_v<Item, CliffordOperation>) {
                const auto gate = inverse ? inverse_clifford(item.gate) : item.gate;
                const auto mapped = apply_clifford(term.word, gate, item.wires);
                if (mapped.phase != Phase::Plus && mapped.phase != Phase::Minus) {
                    throw std::logic_error("Clifford conjugation produced an imaginary phase");
                }
                const auto coeff = mapped.phase == Phase::Minus ? -term.coeff : term.coeff;
                emit(Term<Word>{mapped.word, coeff});
            } else if constexpr (std::is_same_v<Item, BasicPauliRotation<Word>>) {
                const auto& trig = rotation_trig.value();
                const auto mapped = rotation_detail::apply_precomputed_rotation(
                    term, item.generator, trig[0], trig[1]);
                for (std::size_t index = 0; index < mapped.size; ++index) {
                    emit(mapped.terms[index]);
                }
            } else if constexpr (std::is_same_v<Item, SingleWireChannel> ||
                                 std::is_same_v<Item, CorrelatedXXFlip>) {
                if (inverse) {
                    throw std::invalid_argument(
                        "Noise channels do not support inverse propagation");
                }
                item.visit_expansion(term, emit);
            }
        },
        operation);
}

template <typename Word, typename Emit>
void generate_candidates(const BasicOperation<Word>& gate, std::span<const Term<Word>> input,
                         const RotationTrig& trig, Emit&& emit, std::pmr::memory_resource* memory,
                         bool inverse, std::size_t threads) {
    const auto generate_range = [&](std::span<const Term<Word>> source, const auto& output) {
        for (const auto& term : source) {
            visit_expansion(
                gate, term, trig,
                [&](const auto& mapped) {
                    if (mapped.coeff != 0.0) {
                        output(mapped);
                    }
                },
                inverse);
        }
    };
    constexpr std::size_t minimum_chunk = 1024;
    const auto workers = std::min(threads, input.size() / minimum_chunk);
    if (workers <= 1) {
        generate_range(input, emit);
        return;
    }
    std::pmr::vector<std::pmr::vector<Term<Word>>> chunks(workers, memory);
    for_ordered_workers(
        workers, workers,
        [&](std::size_t index) {
            const auto begin = worker_detail::partition_start(input.size(), workers, index);
            const auto end = worker_detail::partition_start(input.size(), workers, index + 1);
            auto& chunk = chunks[index];
            generate_range(input.subspan(begin, end - begin),
                           [&](const auto& mapped) { chunk.push_back(mapped); });
        },
        memory);
    for (const auto& chunk : chunks) {
        for (const auto& candidate : chunk) {
            emit(candidate);
        }
    }
}

template <typename Word>
inline void accumulate_discarded(PropagationStats& stats, const Term<Word>& term) {
    const auto magnitude = std::abs(term.coeff);
    const auto squared = term.coeff * term.coeff;
    const auto next_l1 = stats.discarded_l1 + magnitude;
    const auto next_l2 = stats.discarded_l2_squared + squared;
    if (!std::isfinite(squared) || !std::isfinite(next_l1) || !std::isfinite(next_l2)) {
        throw std::overflow_error("Propagation truncation diagnostics overflowed");
    }
    stats.discarded_l1 = next_l1;
    stats.discarded_l2_squared = next_l2;
    update_counter(stats.discarded_terms, 1, "discarded terms");
}

template <typename Word, typename Sum>
void truncate(Sum& sum, const PropagationOptions& options, PropagationStats& stats) {
    sum.erase_if([&](const Term<Word>& item) {
        const bool below_threshold =
            options.min_abs_coeff > 0.0 && std::abs(item.coeff) < options.min_abs_coeff;
        const bool overweight = options.max_weight && item.word.weight() > *options.max_weight;
        if (below_threshold || overweight) {
            accumulate_discarded(stats, item);
            return true;
        }
        return false;
    });
}

template <typename Word, typename Product>
void multiply_local(const Word& word, std::span<const std::array<Scalar, 2>> local,
                    Product& product) {
    if (local.size() != word.num_wires()) {
        throw std::invalid_argument("Product width mismatch");
    }
    for (std::size_t i = 0; i < Word::limb_count; ++i) {
        const auto axis_x = word.x_masks()[i];
        const auto axis_z = word.z_masks()[i];
        if ((axis_x & axis_z) != 0) {
            product.multiply(0.0);
            return;
        }
        for (auto mask = axis_x | axis_z; mask != 0; mask &= mask - 1) {
            const auto bit = static_cast<std::size_t>(std::countr_zero(mask));
            const auto factor = local[(i * 64) + bit][(axis_z >> bit) & 1U];
            if (factor == 0.0) {
                product.multiply(0.0);
                return;
            }
            product.multiply(factor);
        }
    }
}

struct DirectOverlap {
    Scalar value;
    bool underflow = false;
    void multiply(Scalar factor) {
        const auto next = value * factor;
        underflow = factor != 0 && (underflow || (value != 0 && next == 0));
        value = next;
    }
};

template <typename Word>
inline Scalar product_overlap(const Word& word, std::span<const std::array<Scalar, 2>> local,
                              Scalar scale = 1, bool dual = true) {
    DirectOverlap product{scale};
    multiply_local(word, local, product);
    // Ordinary (non-shared) reverse still stores FP64 seeds.
    if (dual && product.underflow) {
        throw std::overflow_error("Product dual underflow");
    }
    return product.value;
}
template <typename Word> inline Scalar overlap_word(const Word& word, const BasisState& state) {
    if (!state.local().empty()) {
        return product_overlap(word, state.local());
    }
    unsigned parity = 0;
    for (std::size_t limb = 0; limb < Word::limb_count; ++limb) {
        if (word.x_masks()[limb] != 0) {
            return 0.0;
        }
        parity += std::popcount(word.z_masks()[limb] & state.bits()[limb]);
    }
    return parity % 2 == 0 ? 1.0 : -1.0;
}

template <typename Word>
[[nodiscard]] inline Scalar overlap(std::span<const Term<Word>> terms, const BasisState& state) {
    Scalar result = 0.0;
    for (const auto& item : terms) {
        const auto contribution =
            state.local().empty() ? item.coeff * overlap_word(item.word, state)
                                  : product_overlap(item.word, state.local(), item.coeff, false);
        const auto next = result + contribution;
        if (!std::isfinite(next)) {
            throw std::overflow_error("Expectation accumulation overflowed");
        }
        result = next;
    }
    return result;
}

template <typename Word>
using WorkspaceSorted = SortedPauliSum<Word, std::pmr::polymorphic_allocator<Term<Word>>>;

template <typename Sum> [[nodiscard]] Sum make_sum(std::pmr::memory_resource* memory) {
    if constexpr (std::is_constructible_v<Sum, std::pmr::memory_resource*>) {
        return Sum{memory};
    } else {
        if (memory != std::pmr::get_default_resource()) {
            throw std::invalid_argument("Custom storage does not support max_workspace_bytes");
        }
        return Sum{};
    }
}

template <typename Sum, typename Word>
[[nodiscard]] Sum
canonical_observable(const BasicCircuit<Word>& circuit, std::span<const Term<Word>> observable,
                     const PropagationOptions& options, std::pmr::memory_resource* memory) {
    check_input_contribution_limit(observable.size(), options);
    static_cast<void>(checked_byte_size(observable.size(), sizeof(Term<Word>)));

    auto current = make_sum<Sum>(memory);
    for (const auto& item : observable) {
        if (item.word.num_wires() != circuit.num_wires) {
            throw std::invalid_argument("Observable word has the wrong wire count");
        }
    }
    if constexpr (std::is_same_v<Sum, WorkspaceSorted<Word>>) {
        std::pmr::vector<Term<Word>> staging(observable.begin(), observable.end(), memory);
        current.replace_contributions(staging);
    } else {
        for (const auto& item : observable) {
            current.add(item.word, item.coeff);
        }
        current.canonicalize();
    }
    check_term_limit(current.size(), options,
                     TermLimitContext{current.size(), current.size(), 0, std::nullopt});
    return current;
}

template <typename Sum, typename Word>
[[nodiscard]] Sum
apply_and_merge(const BasicOperation<Word>& gate, std::span<const Term<Word>> input_terms,
                const RotationTrig& trig, const PropagationOptions& options,
                PropagationStats& stats, std::pmr::memory_resource* memory, bool inverse,
                std::size_t threads, std::optional<PropagationPosition> position) {
    const auto candidate_count = expanded_count<Word>(gate, input_terms, trig);
    check_term_limit(
        candidate_count, options,
        TermLimitContext{input_terms.size(), stats.peak_terms, stats.generated_terms, position});
    update_counter(stats.generated_terms, candidate_count, "generated terms");

    auto merged = make_sum<Sum>(memory);
    merged.reserve(candidate_count);
    generate_candidates(
        gate, input_terms, trig, [&](const auto& term) { merged.add(term.word, term.coeff); },
        memory, inverse, threads);
    merged.canonicalize();
    update_counter(stats.merged_terms, candidate_count - merged.size(), "merged terms");
    stats.peak_terms = std::max(stats.peak_terms, merged.size());
    return merged;
}

template <typename Sum, typename Word>
[[nodiscard]] auto propagate_sum(const BasicCircuit<Word>& circuit,
                                 std::span<const Term<Word>> observable,
                                 const PropagationOptions& options,
                                 std::pmr::memory_resource* memory, std::size_t threads) {
    validate_circuit(circuit, options);
    using ActiveSum =
        std::conditional_t<std::is_same_v<Sum, SortedPauliSum<Word>>, WorkspaceSorted<Word>, Sum>;
    auto current = canonical_observable<ActiveSum>(circuit, observable, options, memory);
    PropagationStats stats;
    stats.peak_terms = current.size();
    std::pmr::vector<Term<Word>> staging{memory};
    // reverse_index counts every serialized gate from the end, including skipped no-ops.
    for (std::size_t reverse_index = 0; reverse_index < circuit.gates.size(); ++reverse_index) {
        const auto gate_index = circuit.gates.size() - 1 - reverse_index;
        const auto& gate = circuit.gates[gate_index];
        if (is_noop(gate)) {
            continue;
        }
        const auto trig = prepare_trig(gate);
        const auto position = PropagationPosition{gate_index, reverse_index, circuit.gates.size()};
        if constexpr (std::is_same_v<Sum, SortedPauliSum<Word>>) {
            const auto input = current.canonical_terms();
            const auto count = expanded_count(gate, input, trig);
            check_term_limit(
                count, options,
                TermLimitContext{input.size(), stats.peak_terms, stats.generated_terms, position});
            update_counter(stats.generated_terms, count, "generated terms");
            staging.clear();
            staging.reserve(count);
            generate_candidates(
                gate, input, trig, [&](const auto& term) { staging.push_back(term); }, memory,
                false, threads);
            current.replace_contributions(staging);
            update_counter(stats.merged_terms, count - current.size(), "merged terms");
            stats.peak_terms = std::max(stats.peak_terms, current.size());
        } else {
            if constexpr (requires { current.snapshot_into(staging); }) {
                current.snapshot_into(staging);
            } else {
                const auto snapshot = current.snapshot_terms();
                staging.assign(snapshot.begin(), snapshot.end());
            }
            auto merged = apply_and_merge<ActiveSum, Word>(gate, staging, trig, options, stats,
                                                           memory, false, threads, position);
            if constexpr (requires { current.exchange_contents(merged); }) {
                current.exchange_contents(merged);
            } else {
                current = std::move(merged);
            }
        }
        truncate<Word>(current, options, stats);
    }
    return std::pair{std::move(current), stats};
}

} // namespace propagation_detail

struct ExpectationResult {
    Scalar expectation;
    PropagationStats stats;
};

namespace propagation_detail {

template <typename Sum, typename Word>
[[nodiscard]] ExpectationResult
expectation_in_workspace(const BasicCircuit<Word>& circuit, std::span<const Term<Word>> observable,
                         const PropagationOptions& options, std::pmr::memory_resource* memory,
                         std::size_t threads = 1) {
    auto [sum, stats] = propagate_sum<Sum, Word>(circuit, observable, options, memory, threads);
    if constexpr (std::is_same_v<Sum, SortedPauliSum<Word>>) {
        return {overlap<Word>(sum.canonical_terms(), circuit.initial_state), stats};
    } else if constexpr (requires { sum.workspace_snapshot(memory); }) {
        return {overlap<Word>(sum.workspace_snapshot(memory), circuit.initial_state), stats};
    } else {
        return {overlap<Word>(sum.snapshot_terms(), circuit.initial_state), stats};
    }
}

} // namespace propagation_detail

template <typename Sum, typename Word = PropagationWord>
[[nodiscard]] ExpectationResult propagate_expectation(const BasicCircuit<Word>& circuit,
                                                      std::span<const Term<Word>> observable,
                                                      const PropagationOptions& options = {}) {
    WorkspaceResource workspace{options.max_workspace_bytes};
    auto* memory = options.max_workspace_bytes ? &workspace : std::pmr::get_default_resource();
    return propagation_detail::expectation_in_workspace<Sum, Word>(circuit, observable, options,
                                                                   memory);
}

template <typename Sum = HashPauliSum<PropagationWord>>
[[nodiscard]] PropagationResult propagate(const Circuit& circuit,
                                          std::span<const Term<PropagationWord>> observable,
                                          const PropagationOptions& options = {}) {
    using namespace propagation_detail;
    WorkspaceResource workspace{options.max_workspace_bytes};
    auto* memory = options.max_workspace_bytes ? &workspace : std::pmr::get_default_resource();
    auto [sum, stats] = propagate_sum<Sum>(circuit, observable, options, memory, 1);
    auto terms = sum.snapshot_terms();
    const auto expectation = overlap<PropagationWord>(terms, circuit.initial_state);
    return {std::move(terms), expectation, stats};
}

template <typename Sum = HashPauliSum<PropagationWord>>
[[nodiscard]] std::vector<PropagationResult>
propagate_observables(const Circuit& circuit,
                      std::span<const std::vector<Term<PropagationWord>>> observables,
                      const PropagationOptions& options = {}) {
    propagation_detail::validate_circuit(circuit, options);
    std::vector<PropagationResult> results;
    results.reserve(observables.size());
    for (const auto& observable : observables) {
        results.push_back(propagate<Sum>(circuit, observable, options));
    }
    return results;
}

} // namespace pauliprop

#endif // PENNYLANE_PAULIPROP_PROPAGATION_PROPAGATOR_HPP
