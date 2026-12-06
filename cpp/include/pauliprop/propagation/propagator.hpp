#ifndef PENNYLANE_PAULIPROP_PROPAGATION_PROPAGATOR_HPP
#define PENNYLANE_PAULIPROP_PROPAGATION_PROPAGATOR_HPP

#include <pauliprop/kernels/clifford.hpp>
#include <pauliprop/kernels/pauli_rotation.hpp>
#include <pauliprop/storage/pauli_sum.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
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
    [[nodiscard]] const Mask& bits() const noexcept { return bits_; }

  private:
    std::uint32_t num_wires_;
    Mask bits_{};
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
                                    GlobalPhaseOperation>;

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
    // Reserved for a future bounded-workspace engine; any value is rejected.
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

class ResourceLimitError : public std::runtime_error {
  public:
    using std::runtime_error::runtime_error;
};

namespace propagation_detail {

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
    if (options.max_workspace_bytes) {
        throw std::invalid_argument("max_workspace_bytes is not implemented");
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
    return terms.size();
}

inline void update_counter(std::size_t& target, std::size_t increment, const char* label) {
    try {
        target = checked_count_add(target, increment);
    } catch (const ResourceLimitError&) {
        throw ResourceLimitError(std::string("Propagation ") + label + " counter overflowed");
    }
}

inline void check_term_limit(std::size_t count, const PropagationOptions& options) {
    if (options.max_terms && count > *options.max_terms) {
        throw ResourceLimitError("Propagation exceeded max_terms before expansion");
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
                     const RotationTrig& rotation_trig, Emit&& emit) {
    std::visit(
        [&](const auto& item) {
            using Item = std::decay_t<decltype(item)>;
            if constexpr (std::is_same_v<Item, CliffordOperation>) {
                const auto mapped = apply_clifford(term.word, item.gate, item.wires);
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
            }
        },
        operation);
}

template <typename Sum, typename Word>
void add_expansion(Sum& output, const BasicOperation<Word>& operation, const Term<Word>& term,
                   const RotationTrig& trig) {
    visit_expansion<Word>(operation, term, trig, [&](const auto& mapped) {
        if (mapped.coeff != 0.0) {
            output.add(mapped.word, mapped.coeff);
        }
    });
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

template <typename Word> inline Scalar overlap_word(const Word& word, const BasisState& state) {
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
        const auto next = result + (item.coeff * overlap_word(item.word, state));
        if (!std::isfinite(next)) {
            throw std::overflow_error("Expectation accumulation overflowed");
        }
        result = next;
    }
    return result;
}

template <typename Sum, typename Word>
[[nodiscard]] Sum canonical_observable(const BasicCircuit<Word>& circuit,
                                       std::span<const Term<Word>> observable,
                                       const PropagationOptions& options) {
    if (options.max_input_contributions && observable.size() > *options.max_input_contributions) {
        throw ResourceLimitError("Observable exceeded max_input_contributions");
    }
    static_cast<void>(checked_byte_size(observable.size(), sizeof(Term<Word>)));

    Sum current;
    for (const auto& item : observable) {
        if (item.word.num_wires() != circuit.num_wires) {
            throw std::invalid_argument("Observable word has the wrong wire count");
        }
    }
    if constexpr (std::is_same_v<Sum, SortedPauliSum<Word>>) {
        std::vector<Term<Word>> staging(observable.begin(), observable.end());
        current.replace_contributions(staging);
    } else {
        for (const auto& item : observable) {
            current.add(item.word, item.coeff);
        }
        current.canonicalize();
    }
    check_term_limit(current.size(), options);
    return current;
}

template <typename Sum, typename Word>
[[nodiscard]] Sum apply_and_merge(const BasicOperation<Word>& gate,
                                  const std::vector<Term<Word>>& input_terms,
                                  const RotationTrig& trig, const PropagationOptions& options,
                                  PropagationStats& stats) {
    const auto candidate_count = expanded_count<Word>(gate, input_terms, trig);
    check_term_limit(candidate_count, options);
    update_counter(stats.generated_terms, candidate_count, "generated terms");

    Sum merged;
    merged.reserve(candidate_count);
    for (const auto& item : input_terms) {
        add_expansion(merged, gate, item, trig);
    }
    merged.canonicalize();
    update_counter(stats.merged_terms, candidate_count - merged.size(), "merged terms");
    stats.peak_terms = std::max(stats.peak_terms, merged.size());
    return merged;
}

template <typename Sum, typename Word>
[[nodiscard]] auto propagate_sum(const BasicCircuit<Word>& circuit,
                                 std::span<const Term<Word>> observable,
                                 const PropagationOptions& options) {
    validate_circuit(circuit, options);
    auto current = canonical_observable<Sum>(circuit, observable, options);
    PropagationStats stats;
    stats.peak_terms = current.size();
    std::vector<Term<Word>> staging;
    for (auto gate = circuit.gates.rbegin(); gate != circuit.gates.rend(); ++gate) {
        if (is_noop(*gate)) {
            continue;
        }
        const auto trig = prepare_trig(*gate);
        if constexpr (std::is_same_v<Sum, SortedPauliSum<Word>>) {
            const auto input = current.canonical_terms();
            const auto count = expanded_count(*gate, input, trig);
            check_term_limit(count, options);
            update_counter(stats.generated_terms, count, "generated terms");
            staging.clear();
            staging.reserve(count);
            for (const auto& item : input) {
                visit_expansion(*gate, item, trig, [&staging](const auto& mapped) {
                    if (mapped.coeff != 0.0) {
                        staging.push_back(mapped);
                    }
                });
            }
            current.replace_contributions(staging);
            update_counter(stats.merged_terms, count - current.size(), "merged terms");
            stats.peak_terms = std::max(stats.peak_terms, current.size());
        } else {
            current = apply_and_merge<Sum>(*gate, current.snapshot_terms(), trig, options, stats);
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

template <typename Sum, typename Word = PropagationWord>
[[nodiscard]] ExpectationResult propagate_expectation(const BasicCircuit<Word>& circuit,
                                                      std::span<const Term<Word>> observable,
                                                      const PropagationOptions& options = {}) {
    using namespace propagation_detail;
    auto [sum, stats] = propagate_sum<Sum, Word>(circuit, observable, options);
    if constexpr (std::is_same_v<Sum, SortedPauliSum<Word>>) {
        return {overlap<Word>(sum.canonical_terms(), circuit.initial_state), stats};
    } else {
        return {overlap<Word>(sum.snapshot_terms(), circuit.initial_state), stats};
    }
}

template <typename Sum = HashPauliSum<PropagationWord>>
[[nodiscard]] PropagationResult propagate(const Circuit& circuit,
                                          std::span<const Term<PropagationWord>> observable,
                                          const PropagationOptions& options = {}) {
    using namespace propagation_detail;
    auto [sum, stats] = propagate_sum<Sum>(circuit, observable, options);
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
