#include <pauliprop/differentiation/gradient.hpp>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <array>
#include <cmath>
#include <optional>
#include <stdexcept>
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
