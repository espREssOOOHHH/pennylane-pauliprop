#include <pauliprop/algebra/pauli_word.hpp>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <array>
#include <complex>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Complex = std::complex<double>;
using Matrix2 = std::array<std::array<Complex, 2>, 2>;

constexpr Matrix2 matrix_for(pauliprop::Pauli pauli) {
    using enum pauliprop::Pauli;
    switch (pauli) {
    case I:
        return {{{1.0, 0.0}, {0.0, 1.0}}};
    case X:
        return {{{0.0, 1.0}, {1.0, 0.0}}};
    case Y:
        return {{{0.0, Complex{0.0, -1.0}}, {Complex{0.0, 1.0}, 0.0}}};
    case Z:
        return {{{1.0, 0.0}, {0.0, -1.0}}};
    }
    throw std::logic_error("Invalid Pauli value");
}

Matrix2 multiply(const Matrix2& lhs, const Matrix2& rhs) {
    Matrix2 result{};
    for (std::size_t row = 0; row < 2; ++row) {
        for (std::size_t column = 0; column < 2; ++column) {
            for (std::size_t inner = 0; inner < 2; ++inner) {
                result[row][column] += lhs[row][inner] * rhs[inner][column];
            }
        }
    }
    return result;
}

Matrix2 scale(Complex value, const Matrix2& matrix) {
    Matrix2 result{};
    for (std::size_t row = 0; row < 2; ++row) {
        for (std::size_t column = 0; column < 2; ++column) {
            result[row][column] = value * matrix[row][column];
        }
    }
    return result;
}

Complex phase_factor(pauliprop::Phase phase) {
    using namespace pauliprop;
    switch (phase) {
    case Phase::Plus:
        return {1.0, 0.0};
    case Phase::PlusI:
        return {0.0, 1.0};
    case Phase::Minus:
        return {-1.0, 0.0};
    case Phase::MinusI:
        return {0.0, -1.0};
    }
    throw std::logic_error("Invalid phase value");
}

template <std::size_t Limbs> pauliprop::PauliWord<Limbs> one_wire_word(pauliprop::Pauli pauli) {
    pauliprop::PauliWord<Limbs> word{1};
    word.set(0, pauli);
    return word;
}

template <std::size_t Limbs>
void verify_width(std::uint32_t width) { // NOLINT(readability-function-cognitive-complexity)
    using namespace pauliprop;
    PauliWord<Limbs> word{width};
    word.set(width - 1, Pauli::Y);
    REQUIRE(word.at(width - 1) == Pauli::Y);
    REQUIRE(word.weight() == 1);
    for (std::size_t limb = 0; limb < Limbs; ++limb) {
        const auto first_wire = static_cast<std::uint32_t>(limb * 64);
        if (width <= first_wire) {
            REQUIRE(word.x_masks()[limb] == 0);
            REQUIRE(word.z_masks()[limb] == 0);
        } else if (width - first_wire < 64) {
            const auto valid_mask = (std::uint64_t{1} << (width - first_wire)) - 1;
            REQUIRE((word.x_masks()[limb] & ~valid_mask) == 0);
            REQUIRE((word.z_masks()[limb] & ~valid_mask) == 0);
        }
    }

    for (std::uint32_t wire = 0; wire < width - 1; ++wire) {
        REQUIRE(word.at(wire) == Pauli::I);
    }
    for (std::uint32_t wire = width; wire < Limbs * 64; ++wire) {
        REQUIRE_THROWS_AS(word.at(wire), std::out_of_range);
    }
    REQUIRE_THROWS_AS(word.set(width, Pauli::X), std::out_of_range);
}

template <typename Word> Word random_word(std::uint32_t wires, std::mt19937& generator) {
    std::uniform_int_distribution<unsigned> pauli_distribution(0, 3);
    Word word{wires};
    for (std::uint32_t wire = 0; wire < wires; ++wire) {
        word.set(wire, static_cast<pauliprop::Pauli>(pauli_distribution(generator)));
    }
    return word;
}

} // namespace

// Catch2 assertion macros inflate the measured complexity of these table-driven tests.
// NOLINTBEGIN(readability-function-cognitive-complexity)
TEST_CASE("Single-wire Pauli products preserve all sixteen matrix products") {
    using namespace pauliprop;
    constexpr std::array paulis{Pauli::I, Pauli::X, Pauli::Y, Pauli::Z};

    for (const auto lhs_pauli : paulis) {
        for (const auto rhs_pauli : paulis) {
            const auto product = multiply(one_wire_word<1>(lhs_pauli), one_wire_word<1>(rhs_pauli));
            const auto expected = multiply(matrix_for(lhs_pauli), matrix_for(rhs_pauli));
            const auto encoded = scale(phase_factor(product.phase), matrix_for(product.word.at(0)));

            for (std::size_t row = 0; row < 2; ++row) {
                for (std::size_t column = 0; column < 2; ++column) {
                    REQUIRE(encoded[row][column].real() ==
                            Catch::Approx(expected[row][column].real()));
                    REQUIRE(encoded[row][column].imag() ==
                            Catch::Approx(expected[row][column].imag()));
                }
            }
        }
    }
}

TEST_CASE("Random Pauli words obey product, phase, commutation, and weight rules") {
    using namespace pauliprop;
    std::mt19937 generator{0x5041554c}; // NOLINT(bugprone-random-generator-seed)

    for (std::uint32_t wires = 2; wires <= 6; ++wires) {
        for (int sample = 0; sample < 100; ++sample) {
            const auto lhs = random_word<PauliWord<1>>(wires, generator);
            const auto middle = random_word<PauliWord<1>>(wires, generator);
            const auto rhs = random_word<PauliWord<1>>(wires, generator);

            REQUIRE(lhs.weight() <= wires);
            REQUIRE(middle.weight() <= wires);
            REQUIRE(rhs.weight() <= wires);

            const auto lhs_middle = multiply(lhs, middle);
            const auto left_associated = multiply(lhs_middle.word, rhs);
            const auto middle_rhs = multiply(middle, rhs);
            const auto right_associated = multiply(lhs, middle_rhs.word);
            const auto left_phase = (static_cast<unsigned>(lhs_middle.phase) +
                                     static_cast<unsigned>(left_associated.phase)) %
                                    4;
            const auto right_phase = (static_cast<unsigned>(middle_rhs.phase) +
                                      static_cast<unsigned>(right_associated.phase)) %
                                     4;
            REQUIRE(left_associated.word == right_associated.word);
            REQUIRE(left_phase == right_phase);

            const auto forward = multiply(lhs, middle);
            const auto reverse =
                multiply(middle, lhs); // NOLINT(readability-suspicious-call-argument)
            const auto phase_difference =
                (static_cast<unsigned>(forward.phase) + 4 - static_cast<unsigned>(reverse.phase)) %
                4;
            REQUIRE(commutes(lhs, middle) == (phase_difference == 0));
        }
    }
}

TEST_CASE("Pauli words safely address limb boundaries through 512 wires") {
    verify_width<1>(63);
    verify_width<1>(64);
    verify_width<2>(65);
    verify_width<2>(127);
    verify_width<2>(128);
    verify_width<4>(129);
    verify_width<4>(255);
    verify_width<4>(256);
    verify_width<8>(257);
    verify_width<8>(511);
    verify_width<8>(512);

    const auto invalid_masks = std::array<std::uint64_t, 2>{0, 2};
    REQUIRE_THROWS_AS(pauliprop::PauliWord<2>::from_masks(65, invalid_masks, invalid_masks),
                      std::invalid_argument);
    const auto inactive_limb_masks = std::array<std::uint64_t, 2>{0, 1};
    REQUIRE_THROWS_AS(
        pauliprop::PauliWord<2>::from_masks(1, inactive_limb_masks, inactive_limb_masks),
        std::invalid_argument);
}
TEST_CASE("Pauli strings and arbitrary wire labels round trip without endian assumptions") {
    using namespace pauliprop;
    const WireMap<std::string> source_map{{"wire-12", "readout", "ancilla"}};
    PauliWord<1> source{3};
    source.set(source_map.index_of("wire-12"), Pauli::X);
    source.set(source_map.index_of("readout"), Pauli::Y);
    source.set(source_map.index_of("ancilla"), Pauli::Z);

    REQUIRE(source.to_string() == "XYZ");
    const auto parsed = PauliWord<1>::from_string(source.to_string());
    REQUIRE(parsed == source);
    REQUIRE_THROWS_AS(PauliWord<1>::from_string(std::string(65, 'I')), std::invalid_argument);
    REQUIRE_THROWS_AS(PauliWord<1>::from_string("IXAZ"), std::invalid_argument);

    const WireMap<std::string> target_map{{"ancilla", "wire-12", "readout"}};
    PauliWord<1> remapped{3};
    for (std::uint32_t source_wire = 0; source_wire < source_map.size(); ++source_wire) {
        remapped.set(target_map.index_of(source_map.label_at(source_wire)), source.at(source_wire));
    }
    REQUIRE(remapped.to_string() == "ZXY");

    const WireMap<int> sparse_integer_labels{{4, 17, 103}};
    REQUIRE(sparse_integer_labels.index_of(17) == 1);
    REQUIRE(sparse_integer_labels.label_at(2) == 103);
    REQUIRE_THROWS_AS(sparse_integer_labels.index_of(18), std::out_of_range);
}
// NOLINTEND(readability-function-cognitive-complexity)
