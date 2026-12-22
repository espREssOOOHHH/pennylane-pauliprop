#include <pauliprop/detail/ordered_workers.hpp>
#include <pauliprop/differentiation/gradient.hpp>
#include <pauliprop/differentiation/input_vjp.hpp>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <future>
#include <memory_resource>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

using namespace pauliprop;

namespace {

template <typename Work> std::string resource_message(Work&& work) {
    try {
        work();
    } catch (const ResourceLimitError& error) {
        return error.what();
    }
    FAIL("Expected ResourceLimitError");
    return {};
}

} // namespace

TEST_CASE("Cached Reverse preserves support through exact cancellation", "[T21][T22][T23]") {
    constexpr Scalar angle = 0.4;
    const auto generator = PropagationWord::from_string("Y");
    const Circuit circuit{
        1,
        BasisState::zero(1),
        {PauliRotationOperation{generator, angle}, PauliRotationOperation{generator, -angle}},
    };
    const std::array observable{Term{PropagationWord::from_string("X"), 1.0}};
    const std::array<std::size_t, 2> slots{0, 1};
    const std::array direction{0.2, -0.7};

    const auto forward = propagate(circuit, observable);
    REQUIRE((forward.terms.size() == 1));
    REQUIRE((forward.expectation == 0.0));
    const auto jacobian = differentiate(circuit, observable, slots);
    REQUIRE((jacobian.gradient.size() == 2));
    CHECK((jacobian.expectation == 0.0));
    CHECK((jacobian.gradient[0] == Catch::Approx(1.0)));
    CHECK((jacobian.gradient[1] == Catch::Approx(1.0)));
    const auto jvp = differentiate_jvp(circuit, observable, slots, direction);
    CHECK((jvp.expectation == jacobian.expectation));
    CHECK((jvp.gradient[0] == Catch::Approx(-0.5)));
}

TEST_CASE("Local cutoff selects the primal branch and reports its boundary", "[T25]") {
    constexpr Scalar angle = 0.4;
    const Circuit circuit{
        1,
        BasisState::zero(1),
        {PauliRotationOperation{PropagationWord::from_string("Y"), angle}},
    };
    const std::array observable{Term{PropagationWord::from_string("X"), 1.0}};
    const std::array<std::size_t, 1> slots{0};
    const std::array direction{2.0};
    PropagationOptions propagation;
    propagation.min_abs_coeff = std::sin(angle);
    const GradientOptions local{GradientSemantics::LocalTruncated};
    const auto jacobian = differentiate(circuit, observable, slots, propagation, local);
    const auto jvp = differentiate_jvp(circuit, observable, slots, direction, propagation, local);
    CHECK(jacobian.near_truncation_boundary);
    CHECK(jvp.near_truncation_boundary);
    CHECK((jacobian.expectation == Catch::Approx(std::sin(angle))));
    CHECK((jacobian.gradient[0] == Catch::Approx(std::cos(angle))));
    CHECK((jvp.gradient[0] == Catch::Approx(2 * std::cos(angle))));
    CHECK_THROWS_AS(differentiate(circuit, observable, slots, propagation), std::invalid_argument);

    const GradientOptions rewind{GradientSemantics::ApproximateRewind};
    CHECK_THROWS_AS(differentiate_jvp(circuit, observable, slots, direction, propagation, rewind),
                    std::invalid_argument);
    const auto estimate = differentiate(circuit, observable, slots, propagation, rewind);
    CHECK((estimate.expectation == jacobian.expectation));
    CHECK((estimate.gradient[0] == Catch::Approx(jacobian.gradient[0])));

    propagation.min_abs_coeff = 0.5;
    CHECK((differentiate(circuit, observable, slots, propagation, local).gradient[0] == 0.0));
}

TEST_CASE("Cache budget counts support that is invisible to forward term limits", "[T21][T31]") {
    const Circuit circuit{
        1,
        BasisState::zero(1),
        {PauliRotationOperation{PropagationWord::from_string("X"), 0.0}},
    };
    const std::array observable{Term{PropagationWord::from_string("Y"), 1.0}};
    const std::array<std::size_t, 1> slots{0};
    PropagationOptions propagation;
    propagation.max_terms = 1;
    const GradientOptions tiny{GradientSemantics::Exact, 2};
    CHECK((propagate(circuit, observable, propagation).expectation == 0.0));
    CHECK_THROWS_AS(differentiate(circuit, observable, slots, propagation, tiny),
                    ResourceLimitError);
    CHECK((differentiate(circuit, observable, slots, propagation).gradient[0] == -1.0));
}

TEST_CASE("Gradient budget errors retain step, count, limit and cached entries", "[T12][T78]") {
    const Circuit circuit{
        1,
        BasisState::zero(1),
        {PauliRotationOperation{PropagationWord::from_string("Y"), 0.4}},
    };
    const std::array observable{Term{PropagationWord::from_string("X"), 1.0}};
    const std::array<std::size_t, 1> slots{0};
    const auto message = resource_message([&] {
        static_cast<void>(
            differentiate(circuit, observable, slots, {}, {GradientSemantics::Exact, 3}));
    });
    CHECK((message.starts_with("Differentiation exceeded max_gradient_terms: ")));
    for (const auto* field : {
             "count=2",
             "limit=3",
             "cached=2",
             "step_index=0",
             "gate_index=0",
             "reverse_index=0",
             "gates=1",
             "stage=reverse_trace",
         }) {
        CAPTURE(field);
        CHECK((message.find(field) != std::string::npos));
    }

    const auto initial = resource_message([&] {
        static_cast<void>(
            differentiate(circuit, observable, slots, {}, {GradientSemantics::Exact, 0}));
    });
    for (const auto* field : {
             "count=1",
             "limit=0",
             "cached=0",
             "stage=initial",
         }) {
        CAPTURE(field);
        CHECK((initial.find(field) != std::string::npos));
    }
    CHECK((
        differentiate(circuit, observable, slots, {}, {GradientSemantics::Exact, 10}).gradient[0] !=
        0.0));
}

TEST_CASE("Gradient budget diagnostics name rewind undo and unspecified stages", "[T12][T78]") {
    const gradient_detail::GradientBudget undo_budget{
        0,
        4,
        gradient_detail::GradientStep{"rewind_undo", 2, 1, std::nullopt, 4},
    };
    const auto undo = resource_message([&] { gradient_detail::check_budget(1, undo_budget); });
    for (const auto* field : {
             "count=1",
             "limit=4",
             "cached=4",
             "step_index=2",
             "gate_index=1",
             "gates=4",
             "stage=rewind_undo",
         }) {
        CAPTURE(field);
        CHECK((undo.find(field) != std::string::npos));
    }

    const gradient_detail::GradientBudget unspecified{0, 1, gradient_detail::GradientStep{}};
    const auto fallback = resource_message([&] { gradient_detail::check_budget(1, unspecified); });
    CHECK((fallback.find("stage=unspecified") != std::string::npos));
}

// Catch2 expands each trace assertion into several branches.
// NOLINTNEXTLINE(readability-function-cognitive-complexity)
TEST_CASE("Rewind records independent operator and dual support on undo", "[T26][T27]") {
    constexpr Scalar angle = 1.2;
    const auto generator = PropagationWord::from_string("Y");
    const auto x_word = PropagationWord::from_string("X");
    const auto z_word = PropagationWord::from_string("Z");
    const Circuit circuit{
        1,
        BasisState::zero(1),
        {PauliRotationOperation{generator, angle}},
    };
    const std::array observable{Term{x_word, 1.0}};
    const std::array<std::size_t, 1> slots{0};
    PropagationOptions propagation;
    propagation.min_abs_coeff = 0.5;
    struct Step {
        gradient_detail::Support support;
        std::vector<Term<PropagationWord>> dual;
        Scalar discarded_l1;
        std::optional<Scalar> component;
    };
    std::vector<Step> trace;
    const auto result =
        gradient_detail::rewind(circuit, observable, slots, propagation, 8, [&](const auto& step) {
            trace.push_back({
                step.support,
                step.dual == nullptr ? std::vector<Term<PropagationWord>>{}
                                     : step.dual->snapshot_terms(),
                step.stats.discarded_l1,
                step.component == nullptr ? std::nullopt : std::optional<Scalar>(*step.component),
            });
        });
    REQUIRE((trace.size() == 2));
    CHECK((trace[0].support == gradient_detail::Support{z_word}));
    CHECK((trace[0].discarded_l1 == Catch::Approx(std::cos(angle))));
    CHECK((trace[1].support == gradient_detail::Support{x_word}));
    REQUIRE((trace[1].dual.size() == 1));
    CHECK((trace[1].dual.front().word == x_word));
    CHECK((trace[1].dual.front().coeff == Catch::Approx(std::sin(angle))));
    CHECK((trace[1].discarded_l1 == Catch::Approx(std::sin(angle) * std::cos(angle))));
    CHECK((trace[1].component == 0.0));
    CHECK((result.expectation == Catch::Approx(std::sin(angle))));
}

namespace {

template <typename Word>
auto boundary_derivatives(std::uint32_t width, GradientSemantics semantics, bool jvp) {
    const Wire edge = width - 1;
    const Wire neighbor = edge == 0 ? 0 : edge - 1;
    Word first{width};
    first.set(edge, Pauli::Y);
    Word second{width};
    second.set(neighbor, Pauli::X);
    Word x_edge{width};
    x_edge.set(edge, Pauli::X);
    Word joint_z{width};
    joint_z.set(neighbor, Pauli::Z);
    joint_z.set(edge, Pauli::Z);
    const BasicCircuit<Word> circuit{
        width,
        BasisState::from_one_wires(width, std::array{edge}),
        {BasicPauliRotation<Word>{first, 0.4}, BasicPauliRotation<Word>{second, 0.2}},
    };
    const std::array observable{Term{x_edge, 0.4}, Term{joint_z, 1.0}};
    const std::array<std::size_t, 2> slots{0, 1};
    const std::array direction{0.7, -0.4};
    PropagationOptions options;
    options.min_abs_coeff = semantics == GradientSemantics::Exact ? 0.0 : 0.3;
    const GradientOptions gradient{semantics};
    auto* memory = std::pmr::get_default_resource();
    const auto terms = std::span<const Term<Word>>{observable};
    return gradient_detail::own_gradient(
        jvp ? gradient_detail::jvp_in_workspace(circuit, terms, slots, direction, options, gradient,
                                                memory)
            : gradient_detail::differentiate_in_workspace(circuit, terms, slots, options, gradient,
                                                          memory));
}

template <std::size_t Limbs>
void compare_boundary_jvp(std::uint32_t width, GradientSemantics semantics,
                          const GradientResult& jacobian) {
    const auto expected = boundary_derivatives<PropagationWord>(width, semantics, true);
    const auto jvp = boundary_derivatives<PauliWord<Limbs>>(width, semantics, true);
    CHECK((jvp.expectation == expected.expectation));
    CHECK((jvp.gradient == expected.gradient));
    const auto projected = (0.7 * jacobian.gradient[0]) - (0.4 * jacobian.gradient[1]);
    CHECK((jvp.gradient[0] == Catch::Approx(projected).margin(1e-14)));
}

template <std::size_t Limbs>
void compare_boundary_derivatives(std::uint32_t width, GradientSemantics semantics) {
    CAPTURE(width, semantics);
    const auto generic = boundary_derivatives<PropagationWord>(width, semantics, false);
    const auto narrow = boundary_derivatives<PauliWord<Limbs>>(width, semantics, false);
    CHECK((narrow.expectation == generic.expectation));
    CHECK((narrow.gradient == generic.gradient));
    if (semantics != GradientSemantics::ApproximateRewind) {
        compare_boundary_jvp<Limbs>(width, semantics, narrow);
    }
}

template <std::size_t Limbs> void check_boundary_derivatives(std::array<std::uint32_t, 2> widths) {
    constexpr std::array semantics_list{
        GradientSemantics::Exact,
        GradientSemantics::LocalTruncated,
        GradientSemantics::ApproximateRewind,
    };
    for (const auto width : widths) {
        for (const auto semantics : semantics_list) {
            compare_boundary_derivatives<Limbs>(width, semantics);
        }
    }
}

} // namespace

TEST_CASE("Narrow-word gradients match the generic path at every limb boundary", "[T32]") {
    check_boundary_derivatives<1>({1, 64});
    check_boundary_derivatives<2>({65, 128});
    check_boundary_derivatives<4>({129, 256});
    check_boundary_derivatives<8>({257, 512});
}

namespace {

constexpr std::size_t window_budget = std::size_t{64} * 1024;
constexpr std::size_t retained_slots = (window_budget / sizeof(Scalar)) * 3 / 4;

void exercise_failing_vjp_window(WorkspaceResource& workspace) {
    constexpr std::size_t workers = 4;
    constexpr std::size_t failing_slots = (window_budget / sizeof(Scalar)) / 2;
    std::promise<void> first_result;
    const auto first_ready = first_result.get_future();
    const auto compute = [&](std::size_t index) {
        std::pmr::vector<Scalar> gradient{&workspace};
        if (index == 0) {
            gradient.resize(retained_slots);
            first_result.set_value();
        } else if (index == workers - 1) {
            using namespace std::chrono_literals;
            if (first_ready.wait_for(5s) != std::future_status::ready) {
                throw std::runtime_error("First worker did not allocate its row");
            }
            // This row would fit alone but cannot fit alongside the first result.
            gradient.resize(failing_slots);
        }
        return gradient_detail::WorkingGradient{0.0, std::move(gradient), {}, false, {}};
    };
    std::vector<std::size_t> consumed;
    const auto consume = [&](std::size_t index, const auto&) { consumed.push_back(index); };
    REQUIRE_THROWS_AS(
        worker_detail::compute_ordered_windows(workers, workers, &workspace, compute, consume),
        ResourceLimitError);
    CHECK((consumed == std::vector<std::size_t>{0, 1, 2}));
}

} // namespace

TEST_CASE("Ordered VJP windows release retained gradient rows on worker budget failure", "[T33]") {
    WorkspaceResource workspace{window_budget};
    exercise_failing_vjp_window(workspace);
    CHECK((workspace.peak_bytes() > retained_slots * sizeof(Scalar)));
    CHECK((workspace.peak_bytes() <= window_budget));

    std::pmr::vector<std::byte> retry{&workspace};
    retry.resize(window_budget);
    CHECK((workspace.peak_bytes() == window_budget));
}

namespace {

void check_exact_checkpoint_segment(const GradientResult& replay, const GradientResult& full) {
    CHECK((replay.expectation == 0.0));
    CHECK((replay.gradient == std::vector<Scalar>{1.0, 1.0, 0.0, 1.0}));
    CHECK((replay.gradient == full.gradient));
    CHECK((replay.recomputed_steps == 3));
}

} // namespace

TEST_CASE("Checkpoint replay preserves exact gradients across segments", "[T50]") {
    PropagationWord generator{65};
    generator.set(64, Pauli::Y);
    PropagationWord word{65};
    word.set(64, Pauli::X);
    const std::array observable{Term{word, 1.0}};
    const std::array<std::size_t, 4> slots{0, 2, 3, 5};
    const Circuit circuit{
        65,
        BasisState::zero(65),
        {
            PauliRotationOperation{generator, 0.4},
            IdentityOperation{},
            PauliRotationOperation{generator, -0.4},
            GlobalPhaseOperation{},
            IdentityOperation{},
            PauliRotationOperation{generator, 0.0},
        },
    };
    const auto full = differentiate(circuit, observable, slots);
    for (const std::size_t interval : {1, 2, 4, 99}) {
        const auto replay = differentiate(circuit, observable, slots, {},
                                          {GradientSemantics::Exact, 1000, interval});
        CAPTURE(interval);
        check_exact_checkpoint_segment(replay, full);
    }
    const Circuit empty{65, BasisState::zero(65), {}};
    CHECK((differentiate(empty, observable, {}, {}, {GradientSemantics::Exact, 1000, 1})
               .recomputed_steps == 0));
}

TEST_CASE("Local checkpoint replay matches the threshold and nonunitary map", "[T51]") {
    constexpr Scalar angle = 0.3;
    const auto generator = PropagationWord::from_string("Y");
    const std::array observable{Term{PropagationWord::from_string("Z"), 1.0}};
    const std::array<std::size_t, 1> slots{0};
    const Circuit circuit{
        1,
        BasisState::zero(1),
        {
            PauliRotationOperation{generator, angle},
            SingleWireChannel{0, NoiseChannel::AmplitudeDamping, 0.25},
        },
    };
    PropagationOptions options;
    options.min_abs_coeff = 0.75 * std::sin(angle);
    options.max_weight = 1;
    const auto full =
        differentiate(circuit, observable, slots, options, {GradientSemantics::LocalTruncated});
    const auto replay = differentiate(circuit, observable, slots, options,
                                      {GradientSemantics::LocalTruncated, 1000, 1});
    CHECK((replay.expectation == Catch::Approx(0.25 + (0.75 * std::cos(angle)))));
    CHECK((replay.gradient[0] == Catch::Approx(-0.75 * std::sin(angle))));
    CHECK((replay.expectation == full.expectation));
    CHECK((replay.gradient == full.gradient));
    CHECK(replay.near_truncation_boundary);
    CHECK((replay.near_truncation_boundary == full.near_truncation_boundary));
    CHECK((replay.stats.generated_terms == full.stats.generated_terms));
    CHECK((replay.stats.discarded_terms == full.stats.discarded_terms));
    CHECK((replay.recomputed_steps == 2));
}

TEST_CASE("Checkpoint budgets cover retained boundaries and segment trace", "[T52]") {
    const auto generator = PropagationWord::from_string("Y");
    Circuit circuit{1, BasisState::zero(1), {}};
    circuit.gates.assign(64, PauliRotationOperation{generator, 0.2});
    const std::array observable{Term{PropagationWord::from_string("Z"), 1.0}};
    const std::array<std::size_t, 1> slots{0};
    const auto full = differentiate(circuit, observable, slots);
    GradientOptions checkpoint{GradientSemantics::Exact, 1000, 8};
    CHECK((full.gradient == differentiate(circuit, observable, slots, {}, checkpoint).gradient));
    CHECK_THROWS_AS(
        differentiate(circuit, observable, slots, {}, {GradientSemantics::Exact, 1000, 0}),
        std::invalid_argument);
    checkpoint.max_gradient_terms = 64;
    CHECK((full.gradient == differentiate(circuit, observable, slots, {}, checkpoint).gradient));
    CHECK_THROWS_AS(differentiate(circuit, observable, slots, {}, {GradientSemantics::Exact, 64}),
                    ResourceLimitError);
    checkpoint.max_gradient_terms = 32;
    CHECK_THROWS_AS(differentiate(circuit, observable, slots, {}, checkpoint), ResourceLimitError);
    checkpoint.max_gradient_terms = 64;
    CHECK((full.gradient == differentiate(circuit, observable, slots, {}, checkpoint).gradient));
}

namespace {

void check_checkpoint_row(std::size_t index, const gradient_detail::WorkingGradient& result) {
    CHECK((result.recomputed_steps == 11));
    CHECK((result.gradient[0] == Catch::Approx(-static_cast<Scalar>(index + 1) * std::sin(1.1))));
}

void run_checkpoint_windows(WorkspaceResource& workspace) {
    const auto generator = PauliWord<1>::from_string("Y");
    BasicCircuit<PauliWord<1>> circuit{1, BasisState::zero(1), {}};
    circuit.gates.assign(11, BasicPauliRotation<PauliWord<1>>{generator, 0.1});
    const std::array<std::size_t, 1> slots{0};
    std::vector<std::size_t> order;
    const auto consume = [&](std::size_t index, const auto& result) {
        order.push_back(index);
        check_checkpoint_row(index, result);
    };
    bool fail = true;
    const auto compute = [&](std::size_t index) {
        using Word = PauliWord<1>;
        const std::array observable{Term{Word::from_string("Z"), static_cast<Scalar>(index + 1)}};
        const std::size_t budget = fail && index == 2 ? 1 : 1000;
        return gradient_detail::differentiate_in_workspace<Word>(
            circuit, observable, slots, {}, {GradientSemantics::Exact, budget, 4}, &workspace);
    };
    CHECK_THROWS_AS(worker_detail::compute_ordered_windows(8, 4, &workspace, compute, consume),
                    ResourceLimitError);
    CHECK((order == std::vector<std::size_t>{0, 1}));
    fail = false;
    std::vector<std::vector<std::size_t>> orders;
    for (const std::size_t threads : {1, 2, 4, 8}) {
        order.clear();
        worker_detail::compute_ordered_windows(8, threads, &workspace, compute, consume);
        orders.push_back(order);
    }
    const std::vector<std::size_t> expected{0, 1, 2, 3, 4, 5, 6, 7};
    CHECK((orders == std::vector(4, expected)));
}

} // namespace

TEST_CASE("Checkpoint windows release scratch and preserve measurement order", "[T52]") {
    WorkspaceResource workspace{window_budget};
    run_checkpoint_windows(workspace);
    std::pmr::vector<std::byte> retry{&workspace};
    retry.resize(window_budget);
    CHECK((workspace.peak_bytes() == window_budget));
}

static_assert(!std::is_copy_constructible_v<gradient_detail::TraceStep<PauliWord<1>>>);
static_assert(!std::is_copy_assignable_v<gradient_detail::TraceStep<PauliWord<1>>>);

namespace {

using ReplayWord = PauliWord<1>;

std::size_t exercise_checkpoint_sweeps(const BasicCircuit<ReplayWord>& circuit,
                                       WorkspaceResource& workspace, bool fail_replay,
                                       std::size_t term_budget = 1000) {
    using namespace gradient_detail;
    const std::array<std::size_t, 1> slots{0};
    const GradientOptions options{GradientSemantics::Exact, term_budget, 99};
    WorkingGradient result{0.0, std::pmr::vector<Scalar>(1, &workspace), {}, false};
    std::pmr::vector<Term<ReplayWord>> terms{&workspace};
    std::pmr::vector<TraceStep<ReplayWord>> checkpoints{&workspace};
    Coefficients<ReplayWord> dual{&workspace};
    const auto cached = [&] {
        ReverseState<ReplayWord> state{
            Coefficients<ReplayWord>{&workspace},
            WordSupport<ReplayWord>{&workspace},
            terms,
        };
        ReplayWord word{circuit.num_wires};
        word.set(0, Pauli::Z);
        state.primal.add(word, 1.0);
        state.support.insert(word);
        state.primal.snapshot_into(terms);
        const auto count =
            build_reverse_trace(circuit, {}, options, state, checkpoints, result, &workspace);
        dual.add(word, 1.0);
        return count;
    }();
    if (fail_replay) {
        CHECK_THROWS_AS(replay_reverse_trace(circuit, {}, slots,
                                             options.max_gradient_terms - cached,
                                             options.max_gradient_terms, checkpoints, result, terms,
                                             dual, &workspace),
                        ResourceLimitError);
    }
    return workspace.peak_bytes();
}

} // namespace

TEST_CASE("Checkpoint replay PMR failure releases the entire workspace", "[T52]") {
    BasicCircuit<ReplayWord> circuit{1, BasisState::zero(1), {}};
    circuit.gates.assign(64, BasicPauliRotation<ReplayWord>{ReplayWord::from_string("Y"), 0.2});
    WorkspaceResource initial;
    const auto peak = exercise_checkpoint_sweeps(circuit, initial, false);
    WorkspaceResource limited{peak};
    exercise_checkpoint_sweeps(circuit, limited, true);
    std::pmr::vector<std::byte> retry{&limited};
    retry.resize(peak);
    CHECK((limited.peak_bytes() == peak));
}

TEST_CASE("Checkpoint replay retains the damping shift exactly at the cutoff", "[T51]") {
    const auto generator = ReplayWord::from_string("Y");
    const BasicCircuit<ReplayWord> circuit{
        1,
        BasisState::zero(1),
        {
            BasicPauliRotation<ReplayWord>{generator, 0.2},
            SingleWireChannel{0, NoiseChannel::AmplitudeDamping, 0.25},
        },
    };
    const std::array observable{Term{ReplayWord::from_string("Z"), 1.0}};
    const std::array<std::size_t, 1> slots{0};
    for (const auto threshold : {std::nextafter(0.25, 0.0), 0.25, std::nextafter(0.25, 1.0)}) {
        PropagationOptions options;
        options.min_abs_coeff = threshold;
        options.max_weight = 1;
        const auto result = gradient_detail::differentiate_in_workspace<ReplayWord>(
            circuit, observable, slots, options, {GradientSemantics::LocalTruncated, 1000, 1},
            std::pmr::get_default_resource());
        const auto shift = threshold <= 0.25 ? 0.25 : 0.0;
        CHECK((result.expectation == Catch::Approx(shift + (0.75 * std::cos(0.2)))));
        CHECK((result.gradient[0] == Catch::Approx(-0.75 * std::sin(0.2))));
        CHECK(result.near_truncation_boundary);
    }
}

namespace {

void check_checkpoint_interval(const BasicCircuit<ReplayWord>& circuit, std::size_t interval) {
    const std::array observable{Term{ReplayWord::from_string("Z"), 1.0}};
    const std::array<std::size_t, 1> slots{0};
    const GradientOptions options{GradientSemantics::Exact, 1000, interval};
    WorkspaceResource measure;
    const auto run = [&](WorkspaceResource& memory) {
        return gradient_detail::differentiate_in_workspace<ReplayWord>(circuit, observable, slots,
                                                                       {}, options, &memory);
    };
    {
        const auto result = run(measure);
        CHECK((result.recomputed_steps == 12));
        CHECK((result.gradient[0] == Catch::Approx(-std::sin(2.4))));
    }
    WorkspaceResource exact{measure.peak_bytes()};
    CHECK((run(exact).recomputed_steps == 12));
    WorkspaceResource below{measure.peak_bytes() - 1};
    CHECK_THROWS_AS(run(below), ResourceLimitError);
}

} // namespace

TEST_CASE("Checkpoint boundary intervals keep replay and PMR accounting", "[T52]") {
    BasicCircuit<ReplayWord> circuit{1, BasisState::zero(1), {}};
    circuit.gates.assign(12, BasicPauliRotation<ReplayWord>{ReplayWord::from_string("Y"), 0.2});
    for (const std::size_t interval : {1, 12, 13}) {
        check_checkpoint_interval(circuit, interval);
    }
}

TEST_CASE("Correlated XX checkpoint can exhaust the term budget during replay", "[T57]") {
    BasicCircuit<ReplayWord> circuit{2, BasisState::zero(2), {}};
    ReplayWord rotation{2};
    rotation.set(0, Pauli::Y);
    for (std::size_t index = 0; index < 32; ++index) {
        circuit.gates.emplace_back(BasicPauliRotation<ReplayWord>{rotation, 0.2});
        circuit.gates.emplace_back(CorrelatedXXFlip{{0, 1}, 0.25});
    }
    WorkspaceResource workspace;
    exercise_checkpoint_sweeps(circuit, workspace, true, 32);
    WorkspaceResource ample;
    const std::array observable{Term{ReplayWord::from_string("ZI"), 1.0}};
    const std::array<std::size_t, 1> slots{0};
    const auto full = gradient_detail::differentiate_in_workspace<ReplayWord>(
        circuit, observable, slots, {}, {}, &ample);
    const auto retry = gradient_detail::differentiate_in_workspace<ReplayWord>(
        circuit, observable, slots, {}, {GradientSemantics::Exact, 1000, 99}, &workspace);
    CHECK((retry.expectation == full.expectation));
    CHECK((retry.gradient == full.gradient));
}

TEST_CASE("Real product states preserve structural support at zero", "[T59][T60][T62]") {
    auto state = BasisState::zero(1);
    state.prepare(0, true, 0.0);
    const Circuit circuit{
        1,
        state,
        {PauliRotationOperation{PropagationWord::from_string("Y"), 0.0}},
    };
    const std::array observable{Term{PropagationWord::from_string("Z"), 1.0}};
    const std::array<std::size_t, 1> slots{0};
    const auto result = differentiate(circuit, observable, slots);
    CHECK((result.expectation == 0.0));
    CHECK((result.gradient.front() == Catch::Approx(-1.0)));
    WorkspaceResource workspace{std::nullopt};
    const auto shared = gradient_detail::cached_reverse<PropagationWord>(
        circuit, observable, slots, {}, {}, &workspace,
        [&](const auto& word) { return 2.0 * propagation_detail::overlap_word(word, state); });
    CHECK((shared.gradient.front() == Catch::Approx(-2.0)));
    CHECK_THROWS_AS(state.prepare(1, false, 0.0), std::invalid_argument);
}

TEST_CASE("Product partials retain a single zero and release scratch", "[T66][T69]") {
    using namespace gradient_detail;
    const std::array terms{Term{PropagationWord::from_string("XZ"), 1.0}};
    const std::array<LocalState, 2> local{{{0., 1.}, {0., 1.}}};
    const std::array weights{2.};
    std::array<Scalar, 2> result{};
    WorkspaceResource workspace{2 * sizeof(InputFactor)};
    for (int repeat = 0; repeat < 2; ++repeat) {
        result.fill(0.);
        contract_input<PropagationWord>(terms, local, result, 2, weights, &workspace);
        CHECK((result[0] == 2.));
        CHECK((result[1] == 0.));
    }
}

TEST_CASE("Joint replay releases PMR after terminal and seed", "[T69]") {
    using namespace gradient_detail;
    BasicCircuit<ReplayWord> circuit{1, BasisState::zero(1), {}};
    circuit.gates.assign(64, BasicPauliRotation<ReplayWord>{ReplayWord::from_string("Y"), 0.2});
    const std::array observable{Term{ReplayWord::from_string("Z"), 1.0}};
    const std::array<std::size_t, 1> slots{0};
    const std::array<LocalState, 1> local{{{0., 1.}}};
    const std::array weights{1.};
    std::array<Scalar, 1> partials{};
    bool entered = false;
    bool seeded = false;
    const auto run = [&](WorkspaceResource& memory) {
        entered = seeded = false;
        partials.fill(0.);
        return cached_reverse<ReplayWord>(
                   circuit, observable, slots, {}, {GradientSemantics::Exact, 1000, 99}, &memory,
                   [&](const auto& word) {
                       seeded = true;
                       return propagation_detail::overlap_word(word, circuit.initial_state);
                   },
                   [&](auto terms) {
                       entered = true;
                       contract_input<ReplayWord>(terms, local, partials, 1, weights, &memory);
                   })
            .gradient.front();
    };
    WorkspaceResource full;
    const auto expected = run(full);
    const auto peak = full.peak_bytes();
    WorkspaceResource limited{peak - 1};
    CHECK_THROWS_AS(run(limited), ResourceLimitError);
    CHECK((entered && seeded));
    circuit.gates.resize(1);
    CHECK((run(limited) == Catch::Approx(-std::sin(0.2))));
    CHECK((expected == Catch::Approx(-std::sin(12.8))));
}

TEST_CASE("Joint terminal rejects insufficient scratch", "[T69]") {
    using namespace gradient_detail;
    const std::array observable{Term{ReplayWord::from_string("Z"), 1.0}};
    const std::array<LocalState, 1> local{{{0., 1.}}};
    const std::array weights{1.};
    std::array<Scalar, 1> partials{};
    WorkspaceResource terminal{sizeof(InputFactor) - 1};
    const auto contract = [&] {
        contract_input<ReplayWord>(observable, local, partials, 1, weights, &terminal);
    };
    CHECK_THROWS_AS(contract(), ResourceLimitError);
    CHECK_THROWS_AS(contract(), ResourceLimitError);
}

TEST_CASE("Shared reverse keeps scaled seeds through cancellation and contraction", "[T62][T68]") {
    using namespace gradient_detail;
    ScaledProduct tiny;
    tiny.multiply(0x1p-800);
    tiny.multiply(0x1p-400);
    CHECK((tiny.combine({}) == 0.0));
    ScaledProduct total{0.0};
    gather(total, 1., tiny);
    gather(total, -0.5, tiny);
    Scalar result = 0;
    gather(result, 0x1p600, total);
    CHECK((result == 0x1p-601));
    gather(total, -0.5, tiny);
    CHECK_FALSE(nonzero(total));
}

TEST_CASE("Shared reverse checks overflow after exponent alignment", "[T62]") {
    gradient_detail::ScaledProduct large;
    large.multiply(0x1p1023);
    CHECK_THROWS_AS(large.accumulate(large), std::overflow_error);
}
