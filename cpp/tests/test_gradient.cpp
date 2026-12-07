#include <pauliprop/detail/ordered_workers.hpp>
#include <pauliprop/differentiation/gradient.hpp>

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
#include <utility>
#include <vector>

using namespace pauliprop;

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
