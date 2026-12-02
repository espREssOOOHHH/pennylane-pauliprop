#include <pauliprop/kernels/pauli_rotation.hpp>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>
#include <numbers>
#include <random>

// Parenthesized REQUIRE expressions avoid LLVM 18 false positives from
// Catch2 3.4 comparison decomposition (bugprone-chained-comparison).

namespace {

using Word = pauliprop::PauliWord<1>;
using Complex = std::complex<double>;
using Matrix = std::array<std::array<Complex, 4>, 4>;

Matrix multiply(const Matrix& lhs, const Matrix& rhs) {
    Matrix result{};
    for (std::size_t row = 0; row < 4; ++row) {
        for (std::size_t column = 0; column < 4; ++column) {
            for (std::size_t inner = 0; inner < 4; ++inner) {
                result[row][column] += lhs[row][inner] * rhs[inner][column];
            }
        }
    }
    return result;
}

Matrix adjoint(const Matrix& matrix) {
    Matrix result{};
    for (std::size_t row = 0; row < 4; ++row) {
        for (std::size_t column = 0; column < 4; ++column) {
            result[row][column] = std::conj(matrix[column][row]);
        }
    }
    return result;
}

Word word_from_code(std::uint32_t code) {
    Word word{2};
    word.set(0, static_cast<pauliprop::Pauli>(code & 3U));
    word.set(1, static_cast<pauliprop::Pauli>((code >> 2U) & 3U));
    return word;
}

Matrix pauli_matrix(const Word& word) {
    Matrix result{};
    for (std::size_t column = 0; column < 4; ++column) {
        auto row = column;
        Complex amplitude{1.0, 0.0};
        for (std::uint32_t wire = 0; wire < 2; ++wire) {
            const bool bit = (column & (std::size_t{1} << wire)) != 0;
            switch (word.at(wire)) {
            case pauliprop::Pauli::I:
                break;
            case pauliprop::Pauli::X:
                row ^= std::size_t{1} << wire;
                break;
            case pauliprop::Pauli::Y:
                row ^= std::size_t{1} << wire;
                amplitude *= bit ? Complex{0.0, -1.0} : Complex{0.0, 1.0};
                break;
            case pauliprop::Pauli::Z:
                amplitude *= bit ? -1.0 : 1.0;
                break;
            }
        }
        result[row][column] = amplitude;
    }
    return result;
}

Matrix rotation_matrix(const Word& generator, double angle) {
    Matrix result{};
    const auto generator_matrix = pauli_matrix(generator);
    const auto cosine = std::cos(angle / 2.0);
    const auto sine = Complex{0.0, -std::sin(angle / 2.0)};
    for (std::size_t row = 0; row < 4; ++row) {
        for (std::size_t column = 0; column < 4; ++column) {
            result[row][column] = sine * generator_matrix[row][column];
            if (row == column) {
                result[row][column] += cosine;
            }
        }
    }
    return result;
}

Matrix expansion_matrix(const pauliprop::PauliRotationExpansion<Word>& expansion) {
    Matrix result{};
    for (std::size_t term_index = 0; term_index < expansion.size; ++term_index) {
        const auto term_matrix = pauli_matrix(expansion.terms[term_index].word);
        for (std::size_t row = 0; row < 4; ++row) {
            for (std::size_t column = 0; column < 4; ++column) {
                result[row][column] += expansion.terms[term_index].coeff * term_matrix[row][column];
            }
        }
    }
    return result;
}

void require_same_matrix(const Matrix& lhs, const Matrix& rhs) {
    for (std::size_t row = 0; row < 4; ++row) {
        for (std::size_t column = 0; column < 4; ++column) {
            REQUIRE(
                (lhs[row][column].real() == Catch::Approx(rhs[row][column].real()).margin(1e-12)));
            REQUIRE(
                (lhs[row][column].imag() == Catch::Approx(rhs[row][column].imag()).margin(1e-12)));
        }
    }
}

void verify_rotation(const pauliprop::Term<Word>& input, const Word& generator, double angle) {
    using namespace pauliprop;
    const auto actual = apply_pauli_rotation(input, generator, angle);
    const auto unitary = rotation_matrix(generator, angle);
    auto expected = multiply(multiply(adjoint(unitary), pauli_matrix(input.word)), unitary);
    for (auto& row : expected) {
        for (auto& value : row) {
            value *= input.coeff;
        }
    }
    require_same_matrix(expansion_matrix(actual), expected);
}

} // namespace

TEST_CASE("PauliRotation matches dense conjugation at canonical and random angles", "[T08]") {
    constexpr std::uint32_t seed = 0x52504f54;
    CAPTURE(seed);
    std::mt19937 generator{seed}; // NOLINT(bugprone-random-generator-seed)
    std::uniform_real_distribution<double> angle_distribution(-2.0 * std::numbers::pi,
                                                              2.0 * std::numbers::pi);
    std::array<double, 7> angles{
        0.0,
        std::numbers::pi / 2.0,
        std::numbers::pi,
        angle_distribution(generator),
        angle_distribution(generator),
        angle_distribution(generator),
        angle_distribution(generator),
    };

    for (const auto angle : angles) {
        CAPTURE(angle);
        for (std::uint32_t generator_code = 0; generator_code < 16; ++generator_code) {
            const auto pauli_generator = word_from_code(generator_code);
            for (std::uint32_t observable_code = 0; observable_code < 16; ++observable_code) {
                const auto observable = word_from_code(observable_code);
                CAPTURE(generator_code, observable_code);
                verify_rotation(pauliprop::Term<Word>{observable, -0.75}, pauli_generator, angle);
            }
        }
    }
}

TEST_CASE("PauliRotation validates dimensions and finite inputs", "[T08]") {
    using namespace pauliprop;
    const auto term = Term<Word>{Word::from_string("XI"), 1.0};
    const auto generator = Word::from_string("ZI");
    const auto wrong_dimension = PauliWord<1>::from_string("Z");
    REQUIRE_THROWS_AS(apply_pauli_rotation(term, wrong_dimension, 0.5), std::invalid_argument);
    REQUIRE_THROWS_AS(
        apply_pauli_rotation(term, generator, std::numeric_limits<double>::infinity()),
        std::invalid_argument);
    REQUIRE_THROWS_AS(apply_pauli_rotation(Term<Word>{term.word, std::nan("")}, generator, 0.5),
                      std::invalid_argument);
}
