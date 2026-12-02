#include <pauliprop/kernels/clifford.hpp>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <span>
#include <string>

// Parenthesized REQUIRE expressions avoid LLVM 18 false positives from
// Catch2 3.4 comparison decomposition (bugprone-chained-comparison).

namespace {

using Word = pauliprop::PauliWord<1>;
using Complex = std::complex<double>;
using Matrix = std::array<std::array<Complex, 4>, 4>;
using Gate = pauliprop::CliffordGate;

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

Matrix pauli_matrix(const Word& word) {
    Matrix result{};
    for (std::size_t column = 0; column < 4; ++column) {
        std::size_t row = column;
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

Matrix one_wire_gate_matrix(Gate gate, pauliprop::Wire wire) {
    using namespace pauliprop;
    const auto imaginary{Complex{0.0, 1.0}};
    const auto inverse_sqrt_two{1.0 / std::sqrt(2.0)};
    std::array<std::array<Complex, 2>, 2> local{};
    switch (gate) {
    case Gate::X:
        local = {{{0.0, 1.0}, {1.0, 0.0}}};
        break;
    case Gate::Y:
        local = {{{0.0, -imaginary}, {imaginary, 0.0}}};
        break;
    case Gate::Z:
        local = {{{1.0, 0.0}, {0.0, -1.0}}};
        break;
    case Gate::H:
        local = {{{inverse_sqrt_two, inverse_sqrt_two}, {inverse_sqrt_two, -inverse_sqrt_two}}};
        break;
    case Gate::S:
        local = {{{1.0, 0.0}, {0.0, imaginary}}};
        break;
    case Gate::SAdjoint:
        local = {{{1.0, 0.0}, {0.0, -imaginary}}};
        break;
    case Gate::CNOT:
    case Gate::CY:
    case Gate::CZ:
    case Gate::SWAP:
        break;
    }

    Matrix result{};
    for (std::size_t column = 0; column < 4; ++column) {
        const auto input_bit = (column >> wire) & 1U;
        for (std::size_t output_bit = 0; output_bit < 2; ++output_bit) {
            const auto row = (column & ~(std::size_t{1} << wire)) | (output_bit << wire);
            result[row][column] = local[output_bit][input_bit];
        }
    }
    return result;
}

Matrix two_wire_gate_matrix(Gate gate, std::span<const pauliprop::Wire> wires) {
    Matrix result{};
    const auto control = wires[0];
    const auto target = wires[1];
    for (std::size_t column = 0; column < 4; ++column) {
        const bool control_bit = (column & (std::size_t{1} << control)) != 0;
        const bool target_bit = (column & (std::size_t{1} << target)) != 0;
        auto row = column;
        Complex amplitude{1.0, 0.0};
        switch (gate) {
        case Gate::CNOT:
            if (control_bit) {
                row ^= std::size_t{1} << target;
            }
            break;
        case Gate::CY:
            if (control_bit) {
                row ^= std::size_t{1} << target;
                amplitude = target_bit ? Complex{0.0, -1.0} : Complex{0.0, 1.0};
            }
            break;
        case Gate::CZ:
            if (control_bit && target_bit) {
                amplitude = -1.0;
            }
            break;
        case Gate::SWAP:
            if (control_bit != target_bit) {
                row ^= (std::size_t{1} << control) | (std::size_t{1} << target);
            }
            break;
        case Gate::X:
        case Gate::Y:
        case Gate::Z:
        case Gate::H:
        case Gate::S:
        case Gate::SAdjoint:
            break;
        }
        result[row][column] = amplitude;
    }
    return result;
}

Matrix gate_matrix(Gate gate, std::span<const pauliprop::Wire> wires) {
    return wires.size() == 1 ? one_wire_gate_matrix(gate, wires[0])
                             : two_wire_gate_matrix(gate, wires);
}

Complex phase_factor(pauliprop::Phase phase) {
    constexpr std::array phases{
        Complex{1.0, 0.0},
        Complex{0.0, 1.0},
        Complex{-1.0, 0.0},
        Complex{0.0, -1.0},
    };
    return phases[static_cast<std::size_t>(phase)];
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

Word word_from_code(std::uint32_t code) {
    Word word{2};
    word.set(0, static_cast<pauliprop::Pauli>(code & 3U));
    word.set(1, static_cast<pauliprop::Pauli>((code >> 2U) & 3U));
    return word;
}

std::uint8_t compose_phase(pauliprop::Phase lhs, pauliprop::Phase rhs) {
    return static_cast<std::uint8_t>((static_cast<unsigned>(lhs) + static_cast<unsigned>(rhs)) %
                                     4U);
}

} // namespace

TEST_CASE("One-wire Clifford gates map every two-wire Pauli by dense conjugation", "[T07]") {
    using namespace pauliprop;
    constexpr std::array gates{
        CliffordGate::X, CliffordGate::Y, CliffordGate::Z,
        CliffordGate::H, CliffordGate::S, CliffordGate::SAdjoint,
    };
    for (const auto gate : gates) {
        for (const Wire wire : {0U, 1U}) {
            const std::array wires{wire};
            const auto unitary = gate_matrix(gate, wires);
            for (std::uint32_t code = 0; code < 16; ++code) {
                const auto input = word_from_code(code);
                CAPTURE(gate, wire, input.to_string());
                const auto mapped = apply_clifford(input, gate, wires);
                const auto expected =
                    multiply(multiply(adjoint(unitary), pauli_matrix(input)), unitary);
                const auto actual = pauli_matrix(mapped.word);
                Matrix phased{};
                for (std::size_t row = 0; row < 4; ++row) {
                    for (std::size_t column = 0; column < 4; ++column) {
                        phased[row][column] = phase_factor(mapped.phase) * actual[row][column];
                    }
                }
                require_same_matrix(phased, expected);
            }
        }
    }
}

TEST_CASE("Two-wire Clifford gates map all sixteen Pauli combinations", "[T07]") {
    using namespace pauliprop;
    constexpr std::array gates{
        CliffordGate::CNOT,
        CliffordGate::CY,
        CliffordGate::CZ,
        CliffordGate::SWAP,
    };
    for (const auto gate : gates) {
        for (const auto wires : {std::array<Wire, 2>{0, 1}, std::array<Wire, 2>{1, 0}}) {
            const auto unitary = gate_matrix(gate, wires);
            for (std::uint32_t code = 0; code < 16; ++code) {
                const auto input = word_from_code(code);
                CAPTURE(gate, wires[0], wires[1], input.to_string());
                const auto mapped = apply_clifford(input, gate, wires);
                const auto expected =
                    multiply(multiply(adjoint(unitary), pauli_matrix(input)), unitary);
                const auto actual = pauli_matrix(mapped.word);
                Matrix phased{};
                for (std::size_t row = 0; row < 4; ++row) {
                    for (std::size_t column = 0; column < 4; ++column) {
                        phased[row][column] = phase_factor(mapped.phase) * actual[row][column];
                    }
                }
                require_same_matrix(phased, expected);
            }
        }
    }
}

TEST_CASE("Clifford inverse gates restore every Pauli word and phase", "[T07]") {
    using namespace pauliprop;
    constexpr std::array gates{
        CliffordGate::X,  CliffordGate::Y,        CliffordGate::Z,    CliffordGate::H,
        CliffordGate::S,  CliffordGate::SAdjoint, CliffordGate::CNOT, CliffordGate::CY,
        CliffordGate::CZ, CliffordGate::SWAP,
    };
    for (const auto gate : gates) {
        const auto inverse = inverse_clifford(gate);
        const std::array<Wire, 1> one_wire{0};
        const std::array<Wire, 2> two_wires{0, 1};
        const auto wires = detail::is_one_wire_gate(gate) ? std::span<const Wire>{one_wire}
                                                          : std::span<const Wire>{two_wires};
        for (std::uint32_t code = 0; code < 16; ++code) {
            const auto input = word_from_code(code);
            const auto mapped = apply_clifford(input, gate, wires);
            const auto restored = apply_clifford(mapped.word, inverse, wires);
            CAPTURE(gate, input.to_string());
            REQUIRE((restored.word == input));
            REQUIRE((compose_phase(mapped.phase, restored.phase) ==
                     static_cast<std::uint8_t>(Phase::Plus)));
        }
    }
}

TEST_CASE("Clifford gate arity and wire validation is explicit", "[T07]") {
    using namespace pauliprop;
    const auto word = Word::from_string("IX");
    const std::array<Wire, 1> one_wire{0};
    const std::array<Wire, 2> duplicate{1, 1};
    const std::array<Wire, 2> out_of_range{0, 2};
    REQUIRE_THROWS_AS(apply_clifford(word, CliffordGate::CNOT, one_wire), std::invalid_argument);
    REQUIRE_THROWS_AS(apply_clifford(word, CliffordGate::H, duplicate), std::invalid_argument);
    REQUIRE_THROWS_AS(apply_clifford(word, CliffordGate::CY, duplicate), std::invalid_argument);
    REQUIRE_THROWS_AS(apply_clifford(word, CliffordGate::SWAP, out_of_range), std::out_of_range);
    REQUIRE_THROWS_AS(apply_clifford(word, static_cast<CliffordGate>(255), one_wire),
                      std::invalid_argument);
}

TEST_CASE("Clifford mappings preserve Pauli bits across limb boundaries", "[T07]") {
    using namespace pauliprop;
    using WideWord = PauliWord<8>;

    WideWord input{512};
    input.set(64, Pauli::X);
    input.set(511, Pauli::Y);
    const std::array<Wire, 1> h_wire{64};
    const auto hadamard = apply_clifford(input, CliffordGate::H, h_wire);
    REQUIRE((hadamard.word.at(64) == Pauli::Z));
    REQUIRE((hadamard.word.at(511) == Pauli::Y));
    REQUIRE((hadamard.phase == Phase::Plus));

    const std::array<Wire, 2> control_target{511, 64};
    WideWord control_input{512};
    control_input.set(511, Pauli::X);
    const auto cnot = apply_clifford(control_input, CliffordGate::CNOT, control_target);
    REQUIRE((cnot.word.at(511) == Pauli::X));
    REQUIRE((cnot.word.at(64) == Pauli::X));
    REQUIRE((cnot.phase == Phase::Plus));
}

TEST_CASE("Two-wire Clifford gates leave spectator wires unchanged", "[T07]") {
    using namespace pauliprop;
    const std::array<Wire, 2> wires{1, 2};

    const auto cnot = apply_clifford(Word::from_string("XXI"), CliffordGate::CNOT, wires);
    REQUIRE((cnot.word == Word::from_string("XXX")));
    REQUIRE((cnot.phase == Phase::Plus));

    const auto swap = apply_clifford(Word::from_string("YIX"), CliffordGate::SWAP, wires);
    REQUIRE((swap.word == Word::from_string("YXI")));
    REQUIRE((swap.phase == Phase::Plus));
}
