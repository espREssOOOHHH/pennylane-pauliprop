#ifndef PENNYLANE_PAULIPROP_DIFFERENTIATION_GRADIENT_HPP
#define PENNYLANE_PAULIPROP_DIFFERENTIATION_GRADIENT_HPP

#include <pauliprop/differentiation/scaled_dual.hpp>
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
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace pauliprop {

enum class GradientSemantics : std::uint8_t { Exact, LocalTruncated, ApproximateRewind };

struct GradientOptions {
    GradientSemantics semantics = GradientSemantics::Exact;
    // Bounds live structural support and retained trace entries, not workspace bytes.
    std::size_t max_gradient_terms = 1'000'000;
    std::optional<std::size_t> checkpoint_interval = std::nullopt;
};

struct GradientResult {
    Scalar expectation;
    std::vector<Scalar> gradient;
    PropagationStats stats;
    bool near_truncation_boundary;
    std::optional<PropagationStats> rewind_stats = std::nullopt;
    std::size_t recomputed_steps = 0;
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
    std::size_t recomputed_steps = 0;
};

inline GradientResult own_gradient(const WorkingGradient& result) {
    return {
        result.expectation,  std::vector<Scalar>(result.gradient.begin(), result.gradient.end()),
        result.stats,        result.near_truncation_boundary,
        result.rewind_stats, result.recomputed_steps,
    };
}
using propagation_detail::RotationTrig;

template <typename Word>
inline void validate_gradient(const BasicCircuit<Word>& circuit, const PropagationOptions& options,
                              const GradientOptions& gradient_options, bool jvp) {
    propagation_detail::validate_circuit(circuit, options);
    if (gradient_options.checkpoint_interval &&
        (*gradient_options.checkpoint_interval == 0 ||
         gradient_options.semantics == GradientSemantics::ApproximateRewind)) {
        throw std::invalid_argument(
            "checkpoint_interval must be positive and requires Cached Reverse");
    }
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
                return std::holds_alternative<SingleWireChannel>(gate) ||
                       std::holds_alternative<CorrelatedXXFlip>(gate);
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

struct GradientStep {
    std::string_view stage = "unspecified";
    std::optional<std::size_t> step_index = std::nullopt;
    std::optional<std::size_t> gate_index = std::nullopt;
    std::optional<std::size_t> reverse_index = std::nullopt;
    std::size_t gates = 0;
};

struct GradientBudget {
    std::size_t available;
    std::size_t limit;
    GradientStep step;
};

inline std::optional<propagation_detail::PropagationPosition>
propagation_position(const GradientStep& step) {
    if (!step.gate_index) {
        return std::nullopt;
    }
    return propagation_detail::PropagationPosition{
        *step.gate_index,
        step.reverse_index,
        step.gates,
    };
}

inline void check_budget(std::size_t count, const GradientBudget& budget) {
    if (count > budget.available) {
        const auto cached = budget.limit - budget.available;
        std::string message =
            "Differentiation exceeded max_gradient_terms: count=" + std::to_string(count) +
            " limit=" + std::to_string(budget.limit) + " cached=" + std::to_string(cached);
        if (budget.step.step_index) {
            message += " step_index=" + std::to_string(*budget.step.step_index);
        }
        if (budget.step.gate_index) {
            message += " gate_index=" + std::to_string(*budget.step.gate_index);
        }
        if (budget.step.reverse_index) {
            message += " reverse_index=" + std::to_string(*budget.step.reverse_index);
        }
        if (budget.step.gates != 0) {
            message += " gates=" + std::to_string(budget.step.gates);
        }
        message += " stage=";
        message += budget.step.stage;
        throw ResourceLimitError(message);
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
inline WordSupport<Word>
next_support(const WordSupport<Word>& input, const BasicOperation<Word>& gate,
             const RotationTrig& trig, const Coefficients<Word>& merged,
             const PropagationOptions& options, const GradientBudget& budget, bool& boundary,
             bool inverse = false) {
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

    TraceStep(std::size_t index, const RotationTrig& rotation, std::pmr::memory_resource* memory)
        : gate_index{index}, trig{rotation}, primal{memory}, support{memory} {}

    TraceStep(const TraceStep&) = delete;
    TraceStep& operator=(const TraceStep&) = delete;
    TraceStep(TraceStep&&) = default;
    TraceStep& operator=(TraceStep&&) = default;

    [[nodiscard]] std::size_t entries() const {
        return propagation_detail::checked_count_add(primal.size(), support.size());
    }
};

template <typename Word> struct ReverseState {
    Coefficients<Word> primal;
    WordSupport<Word> support;
    std::pmr::vector<Term<Word>>& terms;

    [[nodiscard]] std::size_t entries() const {
        return propagation_detail::checked_count_add(primal.size(), support.size());
    }

    void advance(const BasicOperation<Word>& gate, const RotationTrig& trig,
                 const PropagationOptions& options, const GradientBudget& budget,
                 WorkingGradient& result, TraceStep<Word>* saved,
                 std::pmr::memory_resource* memory) {
        using namespace propagation_detail;
        const auto current = entries();
        check_budget(current, budget);
        auto merged = apply_and_merge<Coefficients<Word>, Word>(gate, terms, trig, options,
                                                                result.stats, memory, false, 1,
                                                                propagation_position(budget.step));
        auto support_budget = budget;
        support_budget.available -= current;
        auto retained = next_support(support, gate, trig, merged, options, support_budget,
                                     result.near_truncation_boundary);
        truncate<Word>(merged, options, result.stats);
        if (saved != nullptr) {
            saved->primal.exchange_contents(primal);
            saved->support.swap(support);
        }
        primal.exchange_contents(merged);
        support.swap(retained);
        primal.snapshot_into(terms);
    }
};

inline bool nonzero(Scalar value) { return value != 0; }
inline bool nonzero(ScaledProduct value) { return value.fraction != 0; }

inline void gather(Scalar& total, Scalar factor, Scalar value) {
    total = detail::checked_sum(total, factor * value);
}

inline void gather(ScaledProduct& total, Scalar factor, ScaledProduct value) {
    value.multiply(factor);
    total.accumulate(value);
}

inline void gather(Scalar& total, Scalar factor, ScaledProduct value) {
    value.multiply(factor);
    total = detail::checked_sum(total, value.combine({}));
}

template <typename Word, typename Dual>
void reverse_step(const BasicCircuit<Word>& circuit, const TraceStep<Word>& step,
                  std::span<const std::size_t> slots, WorkingGradient& result,
                  std::pmr::vector<Term<Word>>& terms, Dual& dual,
                  std::pmr::memory_resource* memory) {
    const auto& gate = circuit.gates[step.gate_index];
    const auto slot = std::lower_bound(slots.begin(), slots.end(), step.gate_index);
    if (slot != slots.end() && *slot == step.gate_index) {
        auto& component = result.gradient[static_cast<std::size_t>(slot - slots.begin())];
        step.primal.snapshot_into(terms);
        for (const auto& term : terms) {
            visit_derivative(gate, term, step.trig, [&](const auto& mapped) {
                gather(component, mapped.coeff, dual.find(mapped.word));
            });
        }
    }

    Dual previous_dual{memory};
    for (const auto& word : step.support) {
        decltype(dual.find(word)) coefficient{0.0};
        propagation_detail::visit_expansion(gate, {word, 1.0}, step.trig, [&](const auto& mapped) {
            gather(coefficient, mapped.coeff, dual.find(mapped.word));
        });
        if (nonzero(coefficient)) {
            previous_dual.add(word, coefficient);
        }
    }
    dual.exchange_contents(previous_dual);
}

template <typename Word, typename Dual>
void drain_reverse_trace(const BasicCircuit<Word>& circuit,
                         std::pmr::vector<TraceStep<Word>>& trace,
                         std::span<const std::size_t> slots, WorkingGradient& result,
                         std::pmr::vector<Term<Word>>& terms, Dual& dual,
                         std::pmr::memory_resource* memory) {
    while (!trace.empty()) {
        reverse_step(circuit, trace.back(), slots, result, terms, dual, memory);
        trace.pop_back();
    }
}

template <typename Word>
void replay_segment(const BasicCircuit<Word>& circuit, TraceStep<Word> checkpoint, std::size_t end,
                    const PropagationOptions& options, std::size_t available,
                    std::size_t total_limit, std::pmr::vector<Term<Word>>& terms,
                    std::pmr::vector<TraceStep<Word>>& trace, WorkingGradient& replay,
                    std::pmr::memory_resource* memory) {
    using namespace propagation_detail;
    ReverseState<Word> state{std::move(checkpoint.primal), std::move(checkpoint.support), terms};
    state.primal.snapshot_into(terms);
    for (std::size_t index = checkpoint.gate_index + 1; index > end; --index) {
        const auto& gate = circuit.gates[index - 1];
        if (is_noop(gate)) {
            continue;
        }
        const auto trig = prepare_trig(gate);
        const auto entries = state.entries();
        trace.emplace_back(index - 1, trig, memory);
        const auto reverse_index = circuit.gates.size() - index;
        const GradientBudget budget{
            available,
            total_limit,
            GradientStep{
                "checkpoint_replay",
                reverse_index,
                index - 1,
                reverse_index,
                circuit.gates.size(),
            },
        };
        state.advance(gate, trig, options, budget, replay, &trace.back(), memory);
        available -= entries;
    }
}

template <typename Word>
std::size_t build_reverse_trace(const BasicCircuit<Word>& circuit,
                                const PropagationOptions& options, const GradientOptions& gradient,
                                ReverseState<Word>& state,
                                std::pmr::vector<TraceStep<Word>>& stored, WorkingGradient& result,
                                std::pmr::memory_resource* memory) {
    using namespace propagation_detail;
    const auto interval = gradient.checkpoint_interval.value_or(1);
    std::size_t steps_to_save = 0;
    std::size_t cached = 0;
    for (std::size_t index = circuit.gates.size(); index > 0; --index) {
        const auto& gate = circuit.gates[index - 1];
        if (is_noop(gate)) {
            continue;
        }
        const auto trig = prepare_trig(gate);
        TraceStep<Word>* saved = nullptr;
        if (steps_to_save == 0) {
            stored.emplace_back(index - 1, trig, memory);
            saved = &stored.back();
            steps_to_save = interval;
        }
        const auto reverse_index = circuit.gates.size() - index;
        const GradientBudget budget{
            gradient.max_gradient_terms - cached,
            gradient.max_gradient_terms,
            GradientStep{
                "reverse_trace",
                reverse_index,
                index - 1,
                reverse_index,
                circuit.gates.size(),
            },
        };
        state.advance(gate, trig, options, budget, result, saved, memory);
        if (saved != nullptr) {
            cached += saved->entries();
        }
        --steps_to_save;
    }
    return cached;
}

template <typename Word, typename Dual>
void replay_reverse_trace(const BasicCircuit<Word>& circuit, const PropagationOptions& options,
                          std::span<const std::size_t> slots, std::size_t available,
                          std::size_t total_limit, std::pmr::vector<TraceStep<Word>>& checkpoints,
                          WorkingGradient& result, std::pmr::vector<Term<Word>>& terms, Dual& dual,
                          std::pmr::memory_resource* memory) {
    std::pmr::vector<TraceStep<Word>> trace{memory};
    std::size_t end = 0;
    while (!checkpoints.empty()) {
        auto checkpoint = std::move(checkpoints.back());
        checkpoints.pop_back();
        available += checkpoint.entries();
        const auto next_end = checkpoint.gate_index + 1;
        // These diagnostics belong to the initial sweep. Replay uses fresh scratch counters.
        WorkingGradient scratch{0.0, std::pmr::vector<Scalar>{memory}, {}, false};
        replay_segment(circuit, std::move(checkpoint), end, options, available, total_limit, terms,
                       trace, scratch, memory);
        result.recomputed_steps += trace.size();
        drain_reverse_trace(circuit, trace, slots, result, terms, dual, memory);
        end = next_end;
    }
}

template <typename Word, typename Dual = Coefficients<Word>, typename Seed = std::nullptr_t,
          typename Terminal = std::nullptr_t>
inline WorkingGradient
cached_reverse(const BasicCircuit<Word>& circuit, std::span<const Term<Word>> observable,
               std::span<const std::size_t> slots, const PropagationOptions& options,
               const GradientOptions& gradient, std::pmr::memory_resource* memory,
               Seed seed = nullptr, Terminal terminal = nullptr) {
    using namespace propagation_detail;
    WorkingGradient result{0.0, std::pmr::vector<Scalar>(slots.size(), memory), {}, false};
    std::pmr::vector<Term<Word>> terms{memory};
    std::pmr::vector<TraceStep<Word>> stored{memory};
    Dual dual{memory};
    const auto cached = [&] {
        ReverseState<Word> state{
            canonical_observable<Coefficients<Word>>(circuit, observable, options, memory),
            WordSupport<Word>{memory},
            terms,
        };
        result.stats.peak_terms = state.primal.size();
        state.primal.snapshot_into(terms);
        check_budget(terms.size(), GradientBudget{
                                       gradient.max_gradient_terms,
                                       gradient.max_gradient_terms,
                                       GradientStep{
                                           "initial",
                                           std::nullopt,
                                           std::nullopt,
                                           std::nullopt,
                                           circuit.gates.size(),
                                       },
                                   });
        for (const auto& item : terms) {
            state.support.insert(item.word);
        }
        const auto count =
            build_reverse_trace(circuit, options, gradient, state, stored, result, memory);
        if constexpr (!std::is_same_v<Terminal, std::nullptr_t>) {
            terminal(std::span<const Term<Word>>{terms});
        }
        if constexpr (std::is_same_v<Seed, std::nullptr_t>) {
            result.expectation = overlap<Word>(terms, circuit.initial_state);
        }
        for (const auto& word : state.support) {
            const auto coeff = [&] {
                if constexpr (std::is_same_v<Seed, std::nullptr_t>) {
                    return overlap_word(word, circuit.initial_state);
                } else {
                    return seed(word);
                }
            }();
            if (nonzero(coeff)) {
                dual.add(word, coeff);
            }
        }
        return count;
    }();

    if (gradient.checkpoint_interval) {
        replay_reverse_trace(circuit, options, slots, gradient.max_gradient_terms - cached,
                             gradient.max_gradient_terms, stored, result, terms, dual, memory);
    } else {
        drain_reverse_trace(circuit, stored, slots, result, terms, dual, memory);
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
    const GradientBudget initial_budget{
        budget,
        budget,
        GradientStep{"initial", std::nullopt, std::nullopt, std::nullopt, circuit.gates.size()},
    };
    check_budget(terms.size(), initial_budget);
    for (const auto& term : terms) {
        support.insert(term.word);
    }
    for (std::size_t index = circuit.gates.size(); index > 0; --index) {
        const auto& gate = circuit.gates[index - 1];
        if (is_noop(gate)) {
            continue;
        }
        const auto trig = prepare_trig(gate);
        const auto reverse_index = circuit.gates.size() - index;
        const GradientStep step{
            "rewind_forward", reverse_index, index - 1, reverse_index, circuit.gates.size(),
        };
        const GradientBudget gate_budget{budget, budget, step};
        {
            auto merged = apply_and_merge<Coefficients<Word>, Word>(gate, terms, trig, options,
                                                                    result.stats, memory, false, 1,
                                                                    propagation_position(step));
            primal.exchange_contents(merged);
        }
        support = next_support(support, gate, trig, primal, options, gate_budget,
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
        const GradientStep step{"rewind_undo", index, index, std::nullopt, circuit.gates.size()};
        const GradientBudget gate_budget{budget, budget, step};
        {
            auto merged = apply_and_merge<Coefficients<Word>, Word>(gate, terms, trig, options,
                                                                    undo_stats, memory, true, 1,
                                                                    propagation_position(step));
            primal.exchange_contents(merged);
        }
        support =
            next_support(support, gate, trig, primal, options, gate_budget, undo_boundary, true);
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
                  const PropagationOptions& options, const GradientBudget& budget,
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
    return cached_reverse(circuit, observable, slots, options, gradient_options, memory);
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
        check_budget(terms.size(), GradientBudget{
                                       gradient_options.max_gradient_terms,
                                       gradient_options.max_gradient_terms,
                                       GradientStep{
                                           "initial",
                                           std::nullopt,
                                           std::nullopt,
                                           std::nullopt,
                                           circuit.gates.size(),
                                       },
                                   });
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
        const auto reverse_index = circuit.gates.size() - index;
        const GradientStep step{
            "jvp", reverse_index, index - 1, reverse_index, circuit.gates.size(),
        };
        const GradientBudget gate_budget{
            gradient_options.max_gradient_terms,
            gradient_options.max_gradient_terms,
            step,
        };
        auto merged = apply_and_merge<Coefficients<Word>, Word>(
            gate, terms, trig, options, result.stats, memory, false, 1, propagation_position(step));
        if (!result.near_truncation_boundary && !diagnostic_support.empty()) {
            diagnostic_support = next_support(diagnostic_support, gate, trig, merged, options,
                                              gate_budget, result.near_truncation_boundary);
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
        auto next_tangent = propagate_tangent<Word>(gate, trig, tangent, terms, merged, scale,
                                                    options, gate_budget, tangent_terms);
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
