#ifndef PENNYLANE_PAULIPROP_DIFFERENTIATION_GRADIENT_HPP
#define PENNYLANE_PAULIPROP_DIFFERENTIATION_GRADIENT_HPP

#include <pauliprop/propagation/propagator.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace pauliprop {

enum class GradientSemantics : std::uint8_t { Exact, LocalTruncated, ApproximateRewind };

struct GradientOptions {
    GradientSemantics semantics = GradientSemantics::Exact;
    // Bounds live structural support and retained trace entries, not workspace bytes.
    std::size_t max_gradient_terms = 1'000'000;
};

struct GradientResult {
    Scalar expectation;
    std::vector<Scalar> gradient;
    PropagationStats stats;
    bool near_truncation_boundary;
    std::optional<PropagationStats> rewind_stats = std::nullopt;
};

namespace gradient_detail {

using Word = PropagationWord;
using Coefficients = HashPauliSum<Word>;
using Support = std::set<Word>;
using propagation_detail::RotationTrig;

inline void validate_gradient(const Circuit& circuit, const PropagationOptions& options,
                              const GradientOptions& gradient_options, bool jvp) {
    propagation_detail::validate_circuit(circuit, options);
    switch (gradient_options.semantics) {
    case GradientSemantics::Exact:
        if (options.min_abs_coeff > 0.0 || options.max_weight) {
            throw std::invalid_argument("Exact gradients require lossless propagation");
        }
        break;
    case GradientSemantics::LocalTruncated:
        break;
    case GradientSemantics::ApproximateRewind:
        if (jvp) {
            throw std::invalid_argument("Approximate Rewind does not support JVP");
        }
        break;
    default:
        throw std::invalid_argument("Unknown gradient semantics");
    }
}

// Each compact input slot names its physical gate in the original circuit order.
inline void validate_slots(const Circuit& circuit, std::span<const std::size_t> gates) {
    for (const auto index : gates) {
        if (index >= circuit.gates.size() ||
            !(std::holds_alternative<PauliRotationOperation>(circuit.gates[index]) ||
              std::holds_alternative<GlobalPhaseOperation>(circuit.gates[index]))) {
            throw std::invalid_argument("Trainable slots require a rotation or global phase");
        }
    }
    if (!std::is_sorted(gates.begin(), gates.end()) ||
        std::adjacent_find(gates.begin(), gates.end()) != gates.end()) {
        throw std::invalid_argument("Trainable gate slots must be sorted and distinct");
    }
}

inline void check_budget(std::size_t count, std::size_t limit) {
    if (count > limit) {
        throw ResourceLimitError("Differentiation exceeded max_gradient_terms");
    }
}

template <typename Emit>
void visit_derivative(const Operation& gate, const Term<Word>& term, const RotationTrig& trig,
                      Emit&& emit) {
    const auto* rotation = std::get_if<PauliRotationOperation>(&gate);
    if (rotation != nullptr && trig && !commutes(term.word, rotation->generator)) {
        const auto& coefficients = trig.value();
        propagation_detail::visit_expansion(
            gate, term, std::array<Scalar, 2>{-coefficients[1], coefficients[0]}, emit);
    }
}

inline bool near_boundary(Scalar coeff, const PropagationOptions& options) {
    const auto threshold = options.min_abs_coeff;
    const auto magnitude = std::abs(coeff);
    return threshold > 0.0 &&
           std::abs(magnitude - threshold) <=
               64 * std::numeric_limits<Scalar>::epsilon() * std::max({1.0, magnitude, threshold});
}

inline bool passes_weight(const Word& word, const PropagationOptions& options) {
    return !options.max_weight || word.weight() <= *options.max_weight;
}

inline Support next_support(const Support& input, const Operation& gate, const RotationTrig& trig,
                            const Coefficients& merged, const PropagationOptions& options,
                            std::size_t budget, bool& boundary) {
    Support result;
    for (const auto& word : input) {
        propagation_detail::visit_expansion(gate, {word, 1.0}, trig, [&](const auto& mapped) {
            if (!passes_weight(mapped.word, options)) {
                return;
            }
            const auto coeff = merged.find(mapped.word);
            boundary = boundary || near_boundary(coeff, options);
            if (std::abs(coeff) >= options.min_abs_coeff) {
                result.insert(mapped.word);
                check_budget(result.size(), budget);
            }
        });
    }
    return result;
}

struct TraceStep {
    std::size_t gate_index;
    RotationTrig trig;
    Coefficients primal;
    Support support;
};

inline GradientResult cached_reverse(const Circuit& circuit, std::span<const Term<Word>> observable,
                                     std::span<const std::size_t> slots,
                                     const PropagationOptions& options, std::size_t budget) {
    using namespace propagation_detail;
    auto primal = canonical_observable<Coefficients>(circuit, observable, options);
    GradientResult result{0.0, std::vector<Scalar>(slots.size()), {}, false};
    result.stats.peak_terms = primal.size();
    auto terms = primal.snapshot_terms();
    Support support;
    check_budget(terms.size(), budget);
    for (const auto& item : terms) {
        support.insert(item.word);
    }

    std::vector<TraceStep> trace;
    std::size_t cached = 0;
    for (std::size_t index = circuit.gates.size(); index > 0; --index) {
        const auto& gate = circuit.gates[index - 1];
        if (is_noop(gate)) {
            continue;
        }
        const auto trig = prepare_trig(gate);
        auto merged = apply_and_merge<Coefficients>(gate, terms, trig, options, result.stats);
        cached = checked_count_add(cached, checked_count_add(support.size(), primal.size()));
        check_budget(cached, budget);
        auto retained = next_support(support, gate, trig, merged, options, budget - cached,
                                     result.near_truncation_boundary);
        truncate<Word>(merged, options, result.stats);
        trace.push_back({index - 1, trig, std::move(primal), std::move(support)});
        primal = std::move(merged);
        support = std::move(retained);
        terms = primal.snapshot_terms();
    }
    result.expectation = overlap<Word>(terms, circuit.initial_state);

    Coefficients dual;
    for (const auto& word : support) {
        const auto coeff = overlap_word(word, circuit.initial_state);
        if (coeff != 0.0) {
            dual.add(word, coeff);
        }
    }
    for (auto step = trace.rbegin(); step != trace.rend(); ++step) {
        const auto& gate = circuit.gates[step->gate_index];
        const auto slot = std::lower_bound(slots.begin(), slots.end(), step->gate_index);
        if (slot != slots.end() && *slot == step->gate_index) {
            auto& component = result.gradient[static_cast<std::size_t>(slot - slots.begin())];
            for (const auto& term : step->primal.snapshot_terms()) {
                visit_derivative(gate, term, step->trig, [&](const auto& mapped) {
                    component =
                        detail::checked_sum(component, mapped.coeff * dual.find(mapped.word));
                });
            }
        }

        Coefficients previous_dual;
        for (const auto& word : step->support) {
            Scalar coefficient = 0.0;
            visit_expansion(gate, {word, 1.0}, step->trig, [&](const auto& mapped) {
                coefficient =
                    detail::checked_sum(coefficient, mapped.coeff * dual.find(mapped.word));
            });
            if (coefficient != 0.0) {
                previous_dual.add(word, coefficient);
            }
        }
        dual = std::move(previous_dual);
    }
    return result;
}

inline Operation inverse_operation(const Operation& gate) {
    if (const auto* rotation = std::get_if<PauliRotationOperation>(&gate)) {
        return PauliRotationOperation{rotation->generator, -rotation->angle};
    }
    auto clifford = std::get<CliffordOperation>(gate);
    if (clifford.gate == CliffordGate::S) {
        clifford.gate = CliffordGate::SAdjoint;
    } else if (clifford.gate == CliffordGate::SAdjoint) {
        clifford.gate = CliffordGate::S;
    }
    return clifford;
}

// A test observer can inspect either sweep without retaining snapshots in production.
struct RewindTraceView {
    std::size_t gate_index;
    const std::vector<Term<Word>>& input;
    const Coefficients& retained;
    const Support& support;
    const PropagationStats& stats;
    const Coefficients* dual = nullptr; // Present for inverse steps.
    const Scalar* component = nullptr;
};

struct IgnoreRewindTrace {
    void operator()([[maybe_unused]] const RewindTraceView& step) const noexcept {}
};

template <typename Observe = IgnoreRewindTrace>
inline GradientResult rewind(const Circuit& circuit, std::span<const Term<Word>> observable,
                             std::span<const std::size_t> slots, const PropagationOptions& options,
                             std::size_t budget, Observe observe = {}) {
    using namespace propagation_detail;
    auto primal = canonical_observable<Coefficients>(circuit, observable, options);
    GradientResult result{0.0, std::vector<Scalar>(slots.size()), {}, false};
    result.stats.peak_terms = primal.size();
    auto terms = primal.snapshot_terms();
    Support support;
    check_budget(terms.size(), budget);
    for (const auto& term : terms) {
        support.insert(term.word);
    }
    for (std::size_t index = circuit.gates.size(); index > 0; --index) {
        const auto& gate = circuit.gates[index - 1];
        if (is_noop(gate)) {
            continue;
        }
        const auto trig = prepare_trig(gate);
        primal = apply_and_merge<Coefficients>(gate, terms, trig, options, result.stats);
        support = next_support(support, gate, trig, primal, options, budget,
                               result.near_truncation_boundary);
        truncate<Word>(primal, options, result.stats);
        observe(RewindTraceView{index - 1, terms, primal, support, result.stats});
        terms = primal.snapshot_terms();
    }
    result.expectation = overlap<Word>(terms, circuit.initial_state);

    Coefficients dual;
    for (const auto& word : support) {
        const auto coeff = overlap_word(word, circuit.initial_state);
        if (coeff != 0.0) {
            dual.add(word, coeff);
        }
    }
    auto slot = slots.begin();
    auto& undo_stats = result.rewind_stats.emplace();
    undo_stats.peak_terms = primal.size();
    bool undo_boundary = false;
    for (std::size_t index = 0; index < circuit.gates.size(); ++index) {
        const auto& gate = circuit.gates[index];
        const Scalar* recorded_component = nullptr;
        if (slot != slots.end() && *slot == index) {
            auto& component = result.gradient[static_cast<std::size_t>(slot - slots.begin())];
            for (const auto& term : terms) {
                // M'(angle) M(angle)^T is the generator action at zero angle.
                visit_derivative(
                    gate, term, std::array<Scalar, 2>{1.0, 0.0}, [&](const auto& partner) {
                        component =
                            detail::checked_sum(component, partner.coeff * dual.find(partner.word));
                    });
            }
            recorded_component = &component;
            ++slot;
        }
        if (is_noop(gate)) {
            continue;
        }
        const auto inverse = inverse_operation(gate);
        const auto trig = prepare_trig(inverse);
        primal = apply_and_merge<Coefficients>(inverse, terms, trig, options, undo_stats);
        support = next_support(support, inverse, trig, primal, options, budget, undo_boundary);
        truncate<Word>(primal, options, undo_stats);

        Coefficients previous_dual;
        for (const auto& term : dual.snapshot_terms()) {
            visit_expansion(inverse, term, trig, [&](const auto& mapped) {
                if (mapped.coeff != 0.0 && support.contains(mapped.word)) {
                    previous_dual.add(mapped.word, mapped.coeff);
                }
            });
        }
        previous_dual.canonicalize();
        dual = std::move(previous_dual);
        observe(
            RewindTraceView{index, terms, primal, support, undo_stats, &dual, recorded_component});
        terms = primal.snapshot_terms();
    }
    return result;
}

inline Coefficients propagate_tangent(const Operation& gate, const RotationTrig& trig,
                                      const Coefficients& tangent,
                                      const std::vector<Term<Word>>& pre_gate_terms,
                                      const Coefficients& retained, Scalar scale,
                                      const PropagationOptions& options, std::size_t budget) {
    Coefficients next;
    const auto emit = [&](const auto& mapped) {
        if (mapped.coeff != 0.0 && passes_weight(mapped.word, options) &&
            (options.min_abs_coeff == 0.0 || retained.find(mapped.word) != 0.0)) {
            next.add(mapped.word, mapped.coeff);
            check_budget(next.storage_size(), budget);
        }
    };
    for (const auto& term : tangent.snapshot_terms()) {
        propagation_detail::visit_expansion(gate, term, trig, emit);
    }
    if (scale != 0.0) {
        for (const auto& term : pre_gate_terms) {
            visit_derivative(gate, term, trig, [&](const auto& mapped) {
                emit(Term<Word>{mapped.word, mapped.coeff * scale});
            });
        }
    }
    next.canonicalize();
    return next;
}

} // namespace gradient_detail

[[nodiscard]] inline GradientResult differentiate(const Circuit& circuit,
                                                  std::span<const Term<PropagationWord>> observable,
                                                  std::span<const std::size_t> slots,
                                                  const PropagationOptions& options = {},
                                                  const GradientOptions& gradient_options = {}) {
    gradient_detail::validate_gradient(circuit, options, gradient_options, false);
    gradient_detail::validate_slots(circuit, slots);
    if (gradient_options.semantics == GradientSemantics::ApproximateRewind) {
        return gradient_detail::rewind(circuit, observable, slots, options,
                                       gradient_options.max_gradient_terms);
    }
    return gradient_detail::cached_reverse(circuit, observable, slots, options,
                                           gradient_options.max_gradient_terms);
}

[[nodiscard]] inline GradientResult
differentiate_jvp(const Circuit& circuit, std::span<const Term<PropagationWord>> observable,
                  std::span<const std::size_t> slots, std::span<const Scalar> direction,
                  const PropagationOptions& options = {},
                  const GradientOptions& gradient_options = {}) {
    using namespace gradient_detail;
    using namespace propagation_detail;
    validate_gradient(circuit, options, gradient_options, true);
    validate_slots(circuit, slots);
    if (slots.size() != direction.size()) {
        throw std::invalid_argument("Tangent shape must match trainable parameters");
    }
    for (const auto item : direction) {
        detail::check_coefficient(item);
    }

    auto primal = canonical_observable<Coefficients>(circuit, observable, options);
    Coefficients tangent;
    GradientResult result{0.0, {}, {}, false};
    result.stats.peak_terms = primal.size();
    auto terms = primal.snapshot_terms();
    // For a near-zero threshold structural zeros also enter the diagnostic.
    Support diagnostic_support;
    if (near_boundary(0.0, options)) {
        check_budget(terms.size(), gradient_options.max_gradient_terms);
        for (const auto& term : terms) {
            diagnostic_support.insert(term.word);
        }
    }
    for (std::size_t index = circuit.gates.size(); index > 0; --index) {
        const auto& gate = circuit.gates[index - 1];
        if (is_noop(gate)) {
            continue;
        }
        const auto trig = prepare_trig(gate);
        auto merged = apply_and_merge<Coefficients>(gate, terms, trig, options, result.stats);
        if (!result.near_truncation_boundary && !diagnostic_support.empty()) {
            diagnostic_support =
                next_support(diagnostic_support, gate, trig, merged, options,
                             gradient_options.max_gradient_terms, result.near_truncation_boundary);
        }
        if (!result.near_truncation_boundary && options.min_abs_coeff > 0.0) {
            merged.for_each_term([&](const auto& word, Scalar coeff) {
                result.near_truncation_boundary =
                    result.near_truncation_boundary ||
                    (passes_weight(word, options) && near_boundary(coeff, options));
            });
        }
        truncate<Word>(merged, options, result.stats);

        const auto slot = std::lower_bound(slots.begin(), slots.end(), index - 1);
        const auto scale = slot != slots.end() && *slot == index - 1
                               ? direction[static_cast<std::size_t>(slot - slots.begin())]
                               : 0.0;
        tangent = propagate_tangent(gate, trig, tangent, terms, merged, scale, options,
                                    gradient_options.max_gradient_terms);
        terms = merged.snapshot_terms();
    }
    result.expectation = overlap<Word>(terms, circuit.initial_state);
    result.gradient.push_back(overlap<Word>(tangent.snapshot_terms(), circuit.initial_state));
    return result;
}

} // namespace pauliprop

#endif // PENNYLANE_PAULIPROP_DIFFERENTIATION_GRADIENT_HPP
