#ifndef PENNYLANE_PAULIPROP_DIFFERENTIATION_GRADIENT_HPP
#define PENNYLANE_PAULIPROP_DIFFERENTIATION_GRADIENT_HPP

#include <pauliprop/propagation/propagator.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory_resource>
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

template <typename Word> using Coefficients = HashPauliSum<Word>;
template <typename Word> using WordSupport = std::pmr::set<Word>;
using Support = WordSupport<PropagationWord>;

struct WorkingGradient {
    Scalar expectation;
    std::pmr::vector<Scalar> gradient;
    PropagationStats stats;
    bool near_truncation_boundary;
    std::optional<PropagationStats> rewind_stats = std::nullopt;
};

inline GradientResult own_gradient(const WorkingGradient& result) {
    return {
        result.expectation,  std::vector<Scalar>(result.gradient.begin(), result.gradient.end()),
        result.stats,        result.near_truncation_boundary,
        result.rewind_stats,
    };
}
using propagation_detail::RotationTrig;

template <typename Word>
inline void validate_gradient(const BasicCircuit<Word>& circuit, const PropagationOptions& options,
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
        if (std::ranges::any_of(circuit.gates, [](const auto& gate) {
                return std::holds_alternative<SingleWireChannel>(gate);
            })) {
            throw std::invalid_argument("Approximate Rewind does not support noise channels");
        }
        break;
    default:
        throw std::invalid_argument("Unknown gradient semantics");
    }
}

// Each compact input slot names its physical gate in the original circuit order.
template <typename Word>
inline void validate_slots(const BasicCircuit<Word>& circuit, std::span<const std::size_t> gates) {
    for (const auto index : gates) {
        if (index >= circuit.gates.size() ||
            !(std::holds_alternative<BasicPauliRotation<Word>>(circuit.gates[index]) ||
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

template <typename Word, typename Emit>
void visit_derivative(const BasicOperation<Word>& gate, const Term<Word>& term,
                      const RotationTrig& trig, Emit&& emit) {
    const auto* rotation = std::get_if<BasicPauliRotation<Word>>(&gate);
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

template <typename Word>
inline bool passes_weight(const Word& word, const PropagationOptions& options) {
    return !options.max_weight || word.weight() <= *options.max_weight;
}

template <typename Word>
inline WordSupport<Word> next_support(const WordSupport<Word>& input,
                                      const BasicOperation<Word>& gate, const RotationTrig& trig,
                                      const Coefficients<Word>& merged,
                                      const PropagationOptions& options, std::size_t budget,
                                      bool& boundary, bool inverse = false) {
    WordSupport<Word> result{input.get_allocator()};
    for (const auto& word : input) {
        propagation_detail::visit_expansion(
            gate, {word, 1.0}, trig,
            [&](const auto& mapped) {
                if (!passes_weight(mapped.word, options)) {
                    return;
                }
                const auto coeff = merged.find(mapped.word);
                boundary = boundary || near_boundary(coeff, options);
                if (std::abs(coeff) >= options.min_abs_coeff) {
                    result.insert(mapped.word);
                    check_budget(result.size(), budget);
                }
            },
            inverse);
    }
    return result;
}

template <typename Word> struct TraceStep {
    std::size_t gate_index;
    RotationTrig trig;
    Coefficients<Word> primal;
    WordSupport<Word> support;
};

template <typename Word>
inline WorkingGradient
cached_reverse(const BasicCircuit<Word>& circuit, std::span<const Term<Word>> observable,
               std::span<const std::size_t> slots, const PropagationOptions& options,
               std::size_t budget, std::pmr::memory_resource* memory) {
    using namespace propagation_detail;
    auto primal = canonical_observable<Coefficients<Word>>(circuit, observable, options, memory);
    WorkingGradient result{0.0, std::pmr::vector<Scalar>(slots.size(), memory), {}, false};
    result.stats.peak_terms = primal.size();
    auto terms = primal.workspace_snapshot(memory);
    WordSupport<Word> support{memory};
    check_budget(terms.size(), budget);
    for (const auto& item : terms) {
        support.insert(item.word);
    }

    std::pmr::vector<TraceStep<Word>> trace{memory};
    std::size_t cached = 0;
    for (std::size_t index = circuit.gates.size(); index > 0; --index) {
        const auto& gate = circuit.gates[index - 1];
        if (is_noop(gate)) {
            continue;
        }
        const auto trig = prepare_trig(gate);
        auto merged = apply_and_merge<Coefficients<Word>, Word>(gate, terms, trig, options,
                                                                result.stats, memory);
        cached = checked_count_add(cached, checked_count_add(support.size(), primal.size()));
        check_budget(cached, budget);
        auto retained = next_support(support, gate, trig, merged, options, budget - cached,
                                     result.near_truncation_boundary);
        truncate<Word>(merged, options, result.stats);
        trace.push_back({
            index - 1,
            trig,
            Coefficients<Word>{memory},
            WordSupport<Word>{memory},
        });
        trace.back().primal.exchange_contents(primal);
        trace.back().support.swap(support);
        primal.exchange_contents(merged);
        support.swap(retained);
        primal.snapshot_into(terms);
    }
    result.expectation = overlap<Word>(terms, circuit.initial_state);

    Coefficients<Word> dual{memory};
    for (const auto& word : support) {
        const auto coeff = overlap_word(word, circuit.initial_state);
        if (coeff != 0.0) {
            dual.add(word, coeff);
        }
    }
    while (!trace.empty()) {
        const auto& step = trace.back();
        const auto& gate = circuit.gates[step.gate_index];
        const auto slot = std::lower_bound(slots.begin(), slots.end(), step.gate_index);
        if (slot != slots.end() && *slot == step.gate_index) {
            auto& component = result.gradient[static_cast<std::size_t>(slot - slots.begin())];
            step.primal.snapshot_into(terms);
            for (const auto& term : terms) {
                visit_derivative(gate, term, step.trig, [&](const auto& mapped) {
                    component =
                        detail::checked_sum(component, mapped.coeff * dual.find(mapped.word));
                });
            }
        }

        Coefficients<Word> previous_dual{memory};
        for (const auto& word : step.support) {
            Scalar coefficient = 0.0;
            visit_expansion(gate, {word, 1.0}, step.trig, [&](const auto& mapped) {
                coefficient =
                    detail::checked_sum(coefficient, mapped.coeff * dual.find(mapped.word));
            });
            if (coefficient != 0.0) {
                previous_dual.add(word, coefficient);
            }
        }
        dual.exchange_contents(previous_dual);
        trace.pop_back();
    }
    return result;
}

// A test observer can inspect either sweep without retaining snapshots in production.
template <typename Word> struct RewindTraceFor {
    std::size_t gate_index;
    std::span<const Term<Word>> input;
    const Coefficients<Word>& retained;
    const WordSupport<Word>& support;
    const PropagationStats& stats;
    const Coefficients<Word>* dual = nullptr; // Present for inverse steps.
    const Scalar* component = nullptr;
};

using RewindTraceView = RewindTraceFor<PropagationWord>;

struct IgnoreRewindTrace {
    template <typename Word>
    void operator()([[maybe_unused]] const RewindTraceFor<Word>& step) const noexcept {}
};

template <typename Word, typename Observe = IgnoreRewindTrace>
inline WorkingGradient
rewind_in_workspace(const BasicCircuit<Word>& circuit, std::span<const Term<Word>> observable,
                    std::span<const std::size_t> slots, const PropagationOptions& options,
                    std::size_t budget, std::pmr::memory_resource* memory, Observe observe = {}) {
    using namespace propagation_detail;
    auto primal = canonical_observable<Coefficients<Word>>(circuit, observable, options, memory);
    WorkingGradient result{0.0, std::pmr::vector<Scalar>(slots.size(), memory), {}, false};
    result.stats.peak_terms = primal.size();
    auto terms = primal.workspace_snapshot(memory);
    WordSupport<Word> support{memory};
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
        {
            auto merged = apply_and_merge<Coefficients<Word>, Word>(gate, terms, trig, options,
                                                                    result.stats, memory);
            primal.exchange_contents(merged);
        }
        support = next_support(support, gate, trig, primal, options, budget,
                               result.near_truncation_boundary);
        truncate<Word>(primal, options, result.stats);
        observe(RewindTraceFor<Word>{index - 1, terms, primal, support, result.stats});
        primal.snapshot_into(terms);
    }
    result.expectation = overlap<Word>(terms, circuit.initial_state);

    Coefficients<Word> dual{memory};
    for (const auto& word : support) {
        const auto coeff = overlap_word(word, circuit.initial_state);
        if (coeff != 0.0) {
            dual.add(word, coeff);
        }
    }
    std::pmr::vector<Term<Word>> dual_terms{memory};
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
        auto trig = prepare_trig(gate);
        if (trig) {
            (*trig)[1] = -(*trig)[1];
        }
        {
            auto merged = apply_and_merge<Coefficients<Word>, Word>(gate, terms, trig, options,
                                                                    undo_stats, memory, true);
            primal.exchange_contents(merged);
        }
        support = next_support(support, gate, trig, primal, options, budget, undo_boundary, true);
        truncate<Word>(primal, options, undo_stats);

        Coefficients<Word> previous_dual{memory};
        dual.snapshot_into(dual_terms);
        for (const auto& term : dual_terms) {
            visit_expansion(
                gate, term, trig,
                [&](const auto& mapped) {
                    if (mapped.coeff != 0.0 && support.contains(mapped.word)) {
                        previous_dual.add(mapped.word, mapped.coeff);
                    }
                },
                true);
        }
        previous_dual.canonicalize();
        dual.exchange_contents(previous_dual);
        observe(RewindTraceFor<Word>{
            index,
            terms,
            primal,
            support,
            undo_stats,
            &dual,
            recorded_component,
        });
        primal.snapshot_into(terms);
    }
    return result;
}

template <typename Word>
inline Coefficients<Word>
propagate_tangent(const BasicOperation<Word>& gate, const RotationTrig& trig,
                  const Coefficients<Word>& tangent, std::span<const Term<Word>> pre_gate_terms,
                  const Coefficients<Word>& retained, Scalar scale,
                  const PropagationOptions& options, std::size_t budget,
                  std::pmr::vector<Term<Word>>& tangent_terms) {
    Coefficients<Word> next{tangent_terms.get_allocator().resource()};
    const auto emit = [&](const auto& mapped) {
        if (mapped.coeff != 0.0 && passes_weight(mapped.word, options) &&
            (options.min_abs_coeff == 0.0 || retained.find(mapped.word) != 0.0)) {
            next.add(mapped.word, mapped.coeff);
            check_budget(next.storage_size(), budget);
        }
    };
    tangent.snapshot_into(tangent_terms);
    for (const auto& term : tangent_terms) {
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

template <typename Word>
[[nodiscard]] WorkingGradient differentiate_in_workspace(const BasicCircuit<Word>& circuit,
                                                         std::span<const Term<Word>> observable,
                                                         std::span<const std::size_t> slots,
                                                         const PropagationOptions& options,
                                                         const GradientOptions& gradient_options,
                                                         std::pmr::memory_resource* memory) {
    validate_gradient(circuit, options, gradient_options, false);
    validate_slots(circuit, slots);
    if (gradient_options.semantics == GradientSemantics::ApproximateRewind) {
        return rewind_in_workspace(circuit, observable, slots, options,
                                   gradient_options.max_gradient_terms, memory);
    }
    return cached_reverse(circuit, observable, slots, options, gradient_options.max_gradient_terms,
                          memory);
}

template <typename Word>
[[nodiscard]] WorkingGradient
jvp_in_workspace(const BasicCircuit<Word>& circuit, std::span<const Term<Word>> observable,
                 std::span<const std::size_t> slots, std::span<const Scalar> direction,
                 const PropagationOptions& options, const GradientOptions& gradient_options,
                 std::pmr::memory_resource* memory) {
    using namespace propagation_detail;
    validate_gradient(circuit, options, gradient_options, true);
    validate_slots(circuit, slots);
    if (slots.size() != direction.size()) {
        throw std::invalid_argument("Tangent shape must match trainable parameters");
    }
    for (const auto item : direction) {
        detail::check_coefficient(item);
    }

    auto primal = canonical_observable<Coefficients<Word>>(circuit, observable, options, memory);
    Coefficients<Word> tangent{memory};
    std::pmr::vector<Term<Word>> tangent_terms{memory};
    WorkingGradient result{0.0, std::pmr::vector<Scalar>{memory}, {}, false};
    result.stats.peak_terms = primal.size();
    auto terms = primal.workspace_snapshot(memory);
    // For a near-zero threshold structural zeros also enter the diagnostic.
    WordSupport<Word> diagnostic_support{memory};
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
        auto merged = apply_and_merge<Coefficients<Word>, Word>(gate, terms, trig, options,
                                                                result.stats, memory);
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
        auto next_tangent =
            propagate_tangent<Word>(gate, trig, tangent, terms, merged, scale, options,
                                    gradient_options.max_gradient_terms, tangent_terms);
        tangent.exchange_contents(next_tangent);
        merged.snapshot_into(terms);
    }
    result.expectation = overlap<Word>(terms, circuit.initial_state);
    tangent.snapshot_into(tangent_terms);
    result.gradient.push_back(overlap<Word>(tangent_terms, circuit.initial_state));
    return result;
}

// Compatibility wrapper for the core's Rewind trace tests.
template <typename Observe>
auto rewind(const Circuit& circuit, std::span<const Term<PropagationWord>> observable,
            std::span<const std::size_t> slots, const PropagationOptions& options,
            std::size_t budget, Observe observe) {
    WorkspaceResource workspace{options.max_workspace_bytes};
    auto* memory = options.max_workspace_bytes ? &workspace : std::pmr::get_default_resource();
    return own_gradient(
        rewind_in_workspace(circuit, observable, slots, options, budget, memory, observe));
}

} // namespace gradient_detail

[[nodiscard]] inline GradientResult differentiate(const Circuit& circuit,
                                                  std::span<const Term<PropagationWord>> observable,
                                                  std::span<const std::size_t> slots,
                                                  const PropagationOptions& options = {},
                                                  const GradientOptions& gradient_options = {}) {
    WorkspaceResource workspace{options.max_workspace_bytes};
    auto* memory = options.max_workspace_bytes ? &workspace : std::pmr::get_default_resource();
    return gradient_detail::own_gradient(gradient_detail::differentiate_in_workspace(
        circuit, observable, slots, options, gradient_options, memory));
}

[[nodiscard]] inline GradientResult
differentiate_jvp(const Circuit& circuit, std::span<const Term<PropagationWord>> observable,
                  std::span<const std::size_t> slots, std::span<const Scalar> direction,
                  const PropagationOptions& options = {},
                  const GradientOptions& gradient_options = {}) {
    WorkspaceResource workspace{options.max_workspace_bytes};
    auto* memory = options.max_workspace_bytes ? &workspace : std::pmr::get_default_resource();
    return gradient_detail::own_gradient(gradient_detail::jvp_in_workspace(
        circuit, observable, slots, direction, options, gradient_options, memory));
}

} // namespace pauliprop

#endif // PENNYLANE_PAULIPROP_DIFFERENTIATION_GRADIENT_HPP
