#include <pauliprop/propagation/propagator.hpp>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <initializer_list>
#include <limits>
#include <memory_resource>
#include <numbers>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

// Parenthesized REQUIRE expressions avoid LLVM 18 false positives from
// Catch2 3.4 comparison decomposition (bugprone-chained-comparison).

namespace {

using namespace pauliprop;
using Word = PropagationWord;
using Observable = std::vector<Term<Word>>;
using Complex = std::complex<Scalar>;

Term<Word> term(std::string_view word, Scalar coefficient) {
    return {Word::from_string(word), coefficient};
}

Scalar coefficient_of(const std::vector<Term<Word>>& terms, std::string_view word) {
    const auto found = std::find_if(terms.begin(), terms.end(), [word](const auto& candidate) {
        return candidate.word.to_string() == word;
    });
    return found == terms.end() ? 0.0 : found->coeff;
}

Circuit fixture_circuit() {
    return {
        2,
        BasisState::zero(2),
        {
            PauliRotationOperation{Word::from_string("XI"), 0.37},
            PauliRotationOperation{Word::from_string("IY"), -0.41},
            PauliRotationOperation{Word::from_string("ZI"), 0.23},
            CliffordOperation{CliffordGate::CNOT, {0, 1}},
        },
    };
}

Observable fixture_observable() {
    return {term("ZI", 1.0), term("IX", 0.5), term("ZZ", 0.25), term("XI", 0.4)};
}

template <typename Work> std::string resource_message(Work&& work) {
    try {
        work();
    } catch (const ResourceLimitError& error) {
        return error.what();
    }
    FAIL("Expected ResourceLimitError");
    return {};
}

void require_resource_fields(std::string_view message, std::string_view prefix,
                             std::initializer_list<std::string_view> fields) {
    REQUIRE((message.starts_with(prefix)));
    for (const auto field : fields) {
        CAPTURE(field);
        REQUIRE((message.find(field) != std::string_view::npos));
    }
}

void require_term(const PropagationResult& result, std::string_view word, Scalar value) {
    REQUIRE((coefficient_of(result.terms, word) == Catch::Approx(value).margin(1e-12)));
}

TEMPLATE_TEST_CASE("Amplitude damping merges the emitted identity before truncation", "[T37][T39]",
                   HashPauliSum<Word>, SortedPauliSum<Word>) {
    const Circuit circuit{
        2,
        BasisState::zero(2),
        {SingleWireChannel{1, NoiseChannel::AmplitudeDamping, 0.25}},
    };
    const Observable observable{term("ZZ", 1.0), term("ZI", -0.25)};
    const auto result = propagate<TestType>(circuit, observable);
    REQUIRE((result.terms.size() == 1));
    require_term(result, "ZZ", 0.75);
    REQUIRE((result.stats.generated_terms == 3));
    REQUIRE((result.stats.merged_terms == 2));
    REQUIRE((result.stats.discarded_terms == 0));
}

TEST_CASE("Channel parameters and target wires are validated at native entry points", "[T39]") {
    REQUIRE_THROWS_AS((SingleWireChannel{0, NoiseChannel::Depolarizing, 1.25}),
                      std::invalid_argument);
    REQUIRE_THROWS_AS((SingleWireChannel{0, NoiseChannel::AmplitudeDamping,
                                         std::numeric_limits<Scalar>::quiet_NaN()}),
                      std::invalid_argument);
    const Circuit invalid{
        1,
        BasisState::zero(1),
        {SingleWireChannel{1, NoiseChannel::Depolarizing, 0.5}},
    };
    REQUIRE_THROWS_AS(propagate(invalid, Observable{}), std::invalid_argument);
}

bool terms_differ(const std::vector<Term<Word>>& lhs, const std::vector<Term<Word>>& rhs) {
    if (lhs.size() != rhs.size()) {
        return true;
    }
    for (std::size_t index = 0; index < lhs.size(); ++index) {
        if (lhs[index].word != rhs[index].word || lhs[index].coeff != rhs[index].coeff) {
            return true;
        }
    }
    return false;
}

Complex one_wire_element(CliffordGate gate, std::size_t output_bit, std::size_t input_bit) {
    constexpr Scalar inverse_sqrt_two = 0.7071067811865475244;
    switch (gate) {
    case CliffordGate::X:
        return output_bit != input_bit ? 1.0 : 0.0;
    case CliffordGate::Y:
        if (output_bit == input_bit) {
            return 0.0;
        }
        return input_bit == 0 ? Complex{0.0, 1.0} : Complex{0.0, -1.0};
    case CliffordGate::Z:
        if (output_bit != input_bit) {
            return 0.0;
        }
        return input_bit == 0 ? 1.0 : -1.0;
    case CliffordGate::H:
        return (output_bit == 1 && input_bit == 1 ? -1.0 : 1.0) * inverse_sqrt_two;
    case CliffordGate::S:
        if (output_bit != input_bit) {
            return 0.0;
        }
        return input_bit == 0 ? Complex{1.0, 0.0} : Complex{0.0, 1.0};
    case CliffordGate::SAdjoint:
        if (output_bit != input_bit) {
            return 0.0;
        }
        return input_bit == 0 ? Complex{1.0, 0.0} : Complex{0.0, -1.0};
    case CliffordGate::CNOT:
    case CliffordGate::CY:
    case CliffordGate::CZ:
    case CliffordGate::SWAP:
        return 0.0;
    }
    return 0.0;
}

void apply_one_wire(std::vector<Complex>& state, CliffordGate gate, Wire wire) {
    std::vector<Complex> output(state.size());
    for (std::size_t column = 0; column < state.size(); ++column) {
        const auto input_bit = (column >> wire) & 1U;
        for (std::size_t output_bit = 0; output_bit < 2; ++output_bit) {
            const auto row = (column & ~(std::size_t{1} << wire)) | (output_bit << wire);
            output[row] += one_wire_element(gate, output_bit, input_bit) * state[column];
        }
    }
    state.swap(output);
}

void apply_two_wire(std::vector<Complex>& state, const CliffordOperation& operation) {
    std::vector<Complex> output(state.size());
    const auto control = operation.wires[0];
    const auto target = operation.wires[1];
    for (std::size_t column = 0; column < state.size(); ++column) {
        const bool control_bit = (column & (std::size_t{1} << control)) != 0;
        const bool target_bit = (column & (std::size_t{1} << target)) != 0;
        auto row = column;
        Complex amplitude{1.0, 0.0};
        switch (operation.gate) {
        case CliffordGate::CNOT:
            if (control_bit) {
                row ^= std::size_t{1} << target;
            }
            break;
        case CliffordGate::CY:
            if (control_bit) {
                row ^= std::size_t{1} << target;
                amplitude = target_bit ? Complex{0.0, -1.0} : Complex{0.0, 1.0};
            }
            break;
        case CliffordGate::CZ:
            if (control_bit && target_bit) {
                amplitude = -1.0;
            }
            break;
        case CliffordGate::SWAP:
            if (control_bit != target_bit) {
                row ^= (std::size_t{1} << control) | (std::size_t{1} << target);
            }
            break;
        case CliffordGate::X:
        case CliffordGate::Y:
        case CliffordGate::Z:
        case CliffordGate::H:
        case CliffordGate::S:
        case CliffordGate::SAdjoint:
            break;
        }
        output[row] += amplitude * state[column];
    }
    state.swap(output);
}

void apply_rotation(std::vector<Complex>& state, const PauliRotationOperation& operation) {
    std::vector<Complex> output(state.size());
    const auto cosine = std::cos(operation.angle / 2.0);
    const auto sine = Complex{0.0, -std::sin(operation.angle / 2.0)};
    for (std::size_t column = 0; column < state.size(); ++column) {
        auto row = column;
        Complex phase{1.0, 0.0};
        for (Wire wire = 0; wire < operation.generator.num_wires(); ++wire) {
            const bool bit = (column & (std::size_t{1} << wire)) != 0;
            switch (operation.generator.at(wire)) {
            case Pauli::I:
                break;
            case Pauli::X:
                row ^= std::size_t{1} << wire;
                break;
            case Pauli::Y:
                row ^= std::size_t{1} << wire;
                phase *= bit ? Complex{0.0, -1.0} : Complex{0.0, 1.0};
                break;
            case Pauli::Z:
                phase *= bit ? -1.0 : 1.0;
                break;
            }
        }
        output[column] += cosine * state[column];
        output[row] += sine * phase * state[column];
    }
    state.swap(output);
}

std::vector<Complex> simulate_state(const Circuit& circuit) {
    std::vector<Complex> state(std::size_t{1} << circuit.num_wires);
    std::size_t initial_index = 0;
    for (std::uint32_t wire = 0; wire < circuit.num_wires; ++wire) {
        if ((circuit.initial_state.bits()[wire / 64] & (std::uint64_t{1} << (wire % 64))) != 0) {
            initial_index |= std::size_t{1} << wire;
        }
    }
    state[initial_index] = 1.0;
    for (const auto& operation : circuit.gates) {
        if (const auto* clifford = std::get_if<CliffordOperation>(&operation)) {
            if (clifford->wires.size() == 1) {
                apply_one_wire(state, clifford->gate, clifford->wires[0]);
            } else {
                apply_two_wire(state, *clifford);
            }
        } else if (const auto* rotation = std::get_if<PauliRotationOperation>(&operation)) {
            apply_rotation(state, *rotation);
        }
    }
    return state;
}

Scalar dense_expectation(const std::vector<Complex>& state, const Observable& observable) {
    Complex result{};
    for (const auto& item : observable) {
        for (std::size_t column = 0; column < state.size(); ++column) {
            auto row = column;
            Complex amplitude{item.coeff, 0.0};
            for (Wire wire = 0; wire < item.word.num_wires(); ++wire) {
                const bool bit = (column & (std::size_t{1} << wire)) != 0;
                switch (item.word.at(wire)) {
                case Pauli::I:
                    break;
                case Pauli::X:
                    row ^= std::size_t{1} << wire;
                    break;
                case Pauli::Y:
                    row ^= std::size_t{1} << wire;
                    amplitude *= bit ? Complex{0.0, -1.0} : Complex{0.0, 1.0};
                    break;
                case Pauli::Z:
                    amplitude *= bit ? -1.0 : 1.0;
                    break;
                }
            }
            result += std::conj(state[row]) * amplitude * state[column];
        }
    }
    REQUIRE((std::abs(result.imag()) < 1e-10));
    return result.real();
}

BasisState random_basis_state(std::uint32_t num_wires, std::mt19937& generator) {
    std::vector<Wire> one_bits;
    for (Wire wire = 0; wire < num_wires; ++wire) {
        if (generator() % 2U != 0) {
            one_bits.push_back(wire);
        }
    }
    return BasisState::from_one_wires(num_wires, one_bits);
}

std::vector<Operation> random_gates(std::uint32_t num_wires, std::mt19937& generator) {
    constexpr std::array one_wire_gates{
        CliffordGate::X, CliffordGate::Y, CliffordGate::Z,
        CliffordGate::H, CliffordGate::S, CliffordGate::SAdjoint,
    };
    constexpr std::array two_wire_gates{
        CliffordGate::CNOT,
        CliffordGate::CY,
        CliffordGate::CZ,
        CliffordGate::SWAP,
    };
    std::uniform_int_distribution<std::uint32_t> gate_kind(0, 11);
    std::uniform_int_distribution<std::uint32_t> wire_choice(0, 11);
    std::uniform_int_distribution<std::uint32_t> pauli_choice(0, 3);
    std::uniform_real_distribution<Scalar> angle_choice(-std::numbers::pi, std::numbers::pi);
    std::vector<Operation> gates;
    for (int gate_index = 0; gate_index < 20; ++gate_index) {
        auto kind = gate_kind(generator);
        if (gate_index % 7 == 0) {
            kind = 10;
        }
        const auto first = wire_choice(generator) % num_wires;
        if (kind < one_wire_gates.size()) {
            gates.push_back(CliffordOperation{
                one_wire_gates[kind],
                {
                    first,
                },
            });
            continue;
        }
        if (kind >= one_wire_gates.size() + two_wire_gates.size()) {
            Word pauli_generator{num_wires};
            for (Wire wire = 0; wire < num_wires; ++wire) {
                pauli_generator.set(wire, static_cast<Pauli>(pauli_choice(generator)));
            }
            gates.push_back(PauliRotationOperation{pauli_generator, angle_choice(generator)});
            continue;
        }
        auto second = wire_choice(generator) % num_wires;
        if (second == first) {
            second = (first + 1) % num_wires;
        }
        gates.push_back(CliffordOperation{
            two_wire_gates[kind - one_wire_gates.size()],
            {
                first,
                second,
            },
        });
    }
    return gates;
}

Observable random_observable(std::uint32_t num_wires, std::mt19937& generator) {
    std::uniform_int_distribution<std::uint32_t> pauli_choice(0, 3);
    std::uniform_real_distribution<Scalar> coefficient_choice(-1.0, 1.0);
    Observable observable;
    for (int item_index = 0; item_index < 4; ++item_index) {
        Word word{num_wires};
        for (Wire wire = 0; wire < num_wires; ++wire) {
            word.set(wire, static_cast<Pauli>(pauli_choice(generator)));
        }
        observable.push_back({word, coefficient_choice(generator)});
    }
    return observable;
}

} // namespace

TEST_CASE("Independent fixed example matches Julia exact final terms", "[T09]") {
    const auto circuit = fixture_circuit();
    const auto observable = fixture_observable();
    const auto sorted = propagate<SortedPauliSum<Word>>(circuit, observable);
    const auto hashed = propagate<HashPauliSum<Word>>(circuit, observable);

    REQUIRE((sorted.expectation == Catch::Approx(0.9491583157201767).margin(1e-12)));
    REQUIRE((sorted.terms.size() == 10));
    require_term(sorted, "IX", 0.5582127434044083);
    require_term(sorted, "IZ", 0.029975541711939835);
    require_term(sorted, "XX", 0.3571878901344828);
    require_term(sorted, "XZ", -0.15524500295764326);
    require_term(sorted, "YI", 0.361615431964962);
    require_term(sorted, "YX", -0.0779734947352688);
    require_term(sorted, "YZ", 0.03388971394365301);
    require_term(sorted, "ZI", 0.9323273456060345);
    require_term(sorted, "ZX", 0.030243046193377053);
    require_term(sorted, "ZZ", -0.013144571597797569);
    REQUIRE((hashed.expectation == Catch::Approx(sorted.expectation).margin(1e-12)));
    REQUIRE((hashed.terms.size() == sorted.terms.size()));
    REQUIRE((sorted.stats.generated_terms > sorted.terms.size()));
    REQUIRE((sorted.stats.peak_terms >= sorted.terms.size()));
}

TEST_CASE("Independent fixed example matches Julia truncated final terms", "[T09][T10][T11]") {
    PropagationOptions options;
    options.min_abs_coeff = 0.2;
    const auto result = propagate(fixture_circuit(), fixture_observable(), options);

    REQUIRE((result.terms.size() == 4));
    require_term(result, "IX", 0.5582127434044083);
    require_term(result, "XX", 0.3571878901344828);
    require_term(result, "YI", 0.361615431964962);
    require_term(result, "ZI", 0.9323273456060345);
    REQUIRE((result.expectation == Catch::Approx(0.9323273456060345).margin(1e-12)));
    REQUIRE((result.stats.discarded_terms > 0));
}

TEST_CASE("Fixed-seed Clifford circuits from 2 to 12 wires match dense statevectors", "[T09]") {
    constexpr std::uint32_t seed = 0x434c4946;
    CAPTURE(seed);
    std::mt19937 generator{seed}; // NOLINT(bugprone-random-generator-seed)
    for (std::uint32_t num_wires = 2; num_wires <= 12; ++num_wires) {
        CAPTURE(num_wires);
        auto basis = random_basis_state(num_wires, generator);
        auto gates = random_gates(num_wires, generator);
        auto observable = random_observable(num_wires, generator);
        const Circuit circuit{
            num_wires,
            basis,
            std::move(gates),
        };
        const auto result = propagate(circuit, observable);
        const auto expected = dense_expectation(simulate_state(circuit), observable);
        REQUIRE((result.expectation == Catch::Approx(expected).margin(1e-10)));
    }
}

TEST_CASE("Truncation merges first and keeps coefficients exactly at threshold", "[T10][T11]") {
    const Circuit circuit{
        2,
        BasisState::zero(2),
        {
            CliffordOperation{
                CliffordGate::X,
                {
                    0,
                },
            },
        },
    };
    const Observable observable{
        term("XI", 0.006), term("XI", 0.006), term("YI", 0.01),  term("ZI", -0.01),
        term("II", 0.004), term("IZ", 0.02),  term("IZ", -0.02),
    };
    PropagationOptions options;
    options.min_abs_coeff = 0.01;
    const auto result = propagate(circuit, observable, options);

    REQUIRE((result.terms.size() == 3));
    require_term(result, "XI", 0.012);
    require_term(result, "YI", -0.01);
    require_term(result, "ZI", 0.01);
    REQUIRE((result.stats.discarded_terms == 1));
    REQUIRE((result.stats.discarded_l1 == Catch::Approx(0.004)));
    REQUIRE((result.stats.discarded_l2_squared == Catch::Approx(0.004 * 0.004)));

    const Circuit empty_circuit{
        2,
        BasisState::zero(2),
        {
            IdentityOperation{},
            GlobalPhaseOperation{},
        },
    };
    PropagationOptions aggressive;
    aggressive.min_abs_coeff = 1.0;
    const auto zero_gate = propagate(empty_circuit, Observable{term("ZI", 0.5)}, aggressive);
    REQUIRE((zero_gate.terms.size() == 1));
    REQUIRE((zero_gate.expectation == Catch::Approx(0.5)));
}

TEST_CASE("Weight filtering and the expectation error bound are explicit", "[T11]") {
    const Circuit circuit{
        2,
        BasisState::zero(2),
        {
            CliffordOperation{
                CliffordGate::H,
                {
                    0,
                },
            },
        },
    };
    const Observable observable{term("II", 1.0), term("XI", 0.4), term("XX", 0.3), term("XZ", 0.2)};
    const auto exact = propagate(circuit, observable);
    PropagationOptions options;
    options.max_weight = 1;
    const auto approximate = propagate(circuit, observable, options);

    REQUIRE((approximate.stats.discarded_terms > 0));
    REQUIRE((approximate.expectation == Catch::Approx(1.4)));
    REQUIRE((std::abs(exact.expectation - approximate.expectation) > 0.0));
    require_term(approximate, "ZI", 0.4);
    REQUIRE((std::abs(exact.expectation - approximate.expectation) <=
             approximate.stats.discarded_l1 + 1e-12));
    for (const auto& item : approximate.terms) {
        REQUIRE((item.word.weight() <= 1));
    }
}

TEST_CASE("Resource and invalid numeric limits fail explicitly", "[T12]") {
    const auto circuit = fixture_circuit();
    const auto observable = fixture_observable();
    PropagationOptions limited;
    limited.max_terms = 1;
    REQUIRE_THROWS_AS(propagate(circuit, observable, limited), ResourceLimitError);

    const Circuit one_rotation{
        2,
        BasisState::zero(2),
        {
            PauliRotationOperation{Word::from_string("XI"), 0.5},
        },
    };
    REQUIRE_THROWS_AS(propagate(one_rotation, Observable{term("ZI", 1.0)}, limited),
                      ResourceLimitError);
    const Circuit zero_angle_rotation{
        2,
        BasisState::zero(2),
        {
            PauliRotationOperation{Word::from_string("XI"), 0.0},
        },
    };
    REQUIRE_NOTHROW(propagate(zero_angle_rotation, Observable{term("ZI", 1.0)}, limited));
    REQUIRE_THROWS_AS(
        propagation_detail::checked_count_add(std::numeric_limits<std::size_t>::max(), 1),
        ResourceLimitError);

    PropagationOptions invalid_threshold;
    invalid_threshold.min_abs_coeff = -0.1;
    REQUIRE_THROWS_AS(propagate(circuit, observable, invalid_threshold), std::invalid_argument);
    invalid_threshold.min_abs_coeff = std::numeric_limits<double>::quiet_NaN();
    REQUIRE_THROWS_AS(propagate(circuit, observable, invalid_threshold), std::invalid_argument);

    auto invalid_observable = observable;
    invalid_observable.front().coeff = std::numeric_limits<double>::infinity();
    REQUIRE_THROWS_AS(propagate(circuit, invalid_observable), std::invalid_argument);
    const Circuit invalid_gate{
        2,
        BasisState::zero(2),
        {
            CliffordOperation{CliffordGate::CNOT, {0, 2}},
        },
    };
    REQUIRE_THROWS_AS(propagate(invalid_gate, observable), std::out_of_range);
    const Circuit invalid_angle{
        2,
        BasisState::zero(2),
        {
            PauliRotationOperation{
                Word::from_string("XI"),
                std::numeric_limits<double>::infinity(),
            },
        },
    };
    REQUIRE_THROWS_AS(propagate(invalid_angle, observable), std::invalid_argument);
}

TEST_CASE("Computational basis overlap handles subsets, parity, and X/Y zeros", "[T13]") {
    const std::array<Wire, 2> one_bits{0, 2};
    const Circuit circuit{3, BasisState::from_one_wires(3, one_bits), {}};
    const Observable observable{
        term("XII", 2.0),   term("IYI", 3.0),  term("ZII", 0.5),
        term("IIZ", -0.25), term("ZIZ", 0.75), term("III", 0.2),
    };
    const auto result = propagate(circuit, observable);

    REQUIRE((result.expectation == Catch::Approx(0.7)));
}

// Catch2 assertion macro expansion inflates the reported complexity.
// NOLINTNEXTLINE(readability-function-cognitive-complexity)
TEST_CASE("Hamiltonian terms and multiple measurements propagate independently", "[T14][T15]") {
    const Circuit circuit{
        2,
        BasisState::zero(2),
        {
            PauliRotationOperation{Word::from_string("XI"), 0.3},
            CliffordOperation{CliffordGate::CNOT, {0, 1}},
        },
    };
    const Observable hamiltonian{
        term("ZI", 1.0), term("ZI", -0.25), term("ZI", 0.25), term("II", 0.5), term("XX", -0.2),
    };
    const std::array<Observable, 3> observables{
        hamiltonian,
        Observable{term("XI", 1.0)},
        Observable{term("YI", 1.0)},
    };
    PropagationOptions options;
    options.min_abs_coeff = 0.15;
    const auto results = propagate_observables(circuit, observables, options);

    REQUIRE((results.size() == observables.size()));
    REQUIRE((results[0].expectation == Catch::Approx(0.5 + std::cos(0.3))));
    REQUIRE(terms_differ(results[1].terms, results[2].terms));
    for (std::size_t index = 0; index < observables.size(); ++index) {
        const auto separate = propagate(circuit, observables[index], options);
        REQUIRE((results[index].expectation == Catch::Approx(separate.expectation).margin(1e-12)));
        REQUIRE((!terms_differ(results[index].terms, separate.terms)));
        REQUIRE((results[index].stats.generated_terms == separate.stats.generated_terms));
        REQUIRE((results[index].stats.merged_terms == separate.stats.merged_terms));
        REQUIRE((results[index].stats.discarded_terms == separate.stats.discarded_terms));
        REQUIRE((results[index].stats.discarded_l1 ==
                 Catch::Approx(separate.stats.discarded_l1).margin(1e-12)));
    }

    const Circuit preserve_z{
        1,
        BasisState::zero(1),
        {
            CliffordOperation{
                CliffordGate::Z,
                {0},
            },
        },
    };
    const std::array<Observable, 2> small{
        Observable{
            term("Z", 0.006),
        },
        Observable{
            term("Z", 0.006),
        },
    };
    PropagationOptions small_options;
    small_options.min_abs_coeff = 0.01;
    const auto independent = propagate_observables(preserve_z, small, small_options);
    REQUIRE((independent[0].terms.empty()));
    REQUIRE((independent[1].terms.empty()));
    REQUIRE((propagate(preserve_z, Observable{term("Z", 0.012)}, small_options).terms.size() == 1));
}

TEST_CASE("Basis state and circuit dimensions are validated", "[T12][T13]") {
    const std::array<Wire, 2> repeated{1, 1};
    const std::array<Wire, 1> outside{3};
    REQUIRE_THROWS_AS(BasisState::from_one_wires(3, repeated), std::invalid_argument);
    REQUIRE_THROWS_AS(BasisState::from_one_wires(3, outside), std::out_of_range);
    const Circuit wrong_state{2, BasisState::zero(3), {}};
    REQUIRE_THROWS_AS(propagate(wrong_state, Observable{term("ZI", 1.0)}), std::invalid_argument);
}

TEST_CASE("Empty measurement batches validate the circuit and options", "[T12][T15]") {
    const Circuit valid{2, BasisState::zero(2), {}};
    const std::vector<Observable> empty;
    REQUIRE((propagate_observables(valid, empty).empty()));
    const Circuit invalid{2, BasisState::zero(1), {}};
    REQUIRE_THROWS_AS(propagate_observables(invalid, empty), std::invalid_argument);
    PropagationOptions options;
    options.min_abs_coeff = -1.0;
    REQUIRE_THROWS_AS(propagate_observables(valid, empty, options), std::invalid_argument);
}

TEST_CASE("Resource caps distinguish contributions from canonical terms", "[T12]") {
    const Circuit circuit{1, BasisState::zero(1), {}};
    PropagationOptions options;
    options.max_terms = 1;
    const Observable duplicates{term("X", 1.0), term("Z", 1.0), term("Z", -1.0)};
    REQUIRE((propagate(circuit, duplicates, options).terms.size() == 1));
    options.max_input_contributions = 2;
    REQUIRE_THROWS_AS(propagate(circuit, duplicates, options), ResourceLimitError);
    options.max_input_contributions = 3;
    REQUIRE((propagate(circuit, duplicates, options).terms.size() == 1));
    options.max_input_contributions = 0;
    REQUIRE_THROWS_AS(propagate(circuit, duplicates, options), ResourceLimitError);
    options.max_input_contributions.reset();
    options.max_workspace_bytes = 1;
    REQUIRE_THROWS_AS(propagate(circuit, duplicates, options), ResourceLimitError);
    REQUIRE_THROWS_AS(
        propagation_detail::checked_byte_size(std::numeric_limits<std::size_t>::max(), 2),
        ResourceLimitError);
}

TEST_CASE("Resource errors retain propagation positions and statistics", "[T12][T78]") {
    const Circuit empty{1, BasisState::zero(1), {}};
    PropagationOptions options;
    options.max_terms = 1;
    const Observable multiple{term("X", 1.0), term("Z", 1.0)};
    const auto initial =
        resource_message([&] { static_cast<void>(propagate(empty, multiple, options)); });
    require_resource_fields(initial, "Propagation exceeded max_terms before expansion: ",
                            {
                                "candidates=2",
                                "limit=1",
                                "stage=initial",
                                "current_terms=2",
                                "peak_terms=2",
                                "generated_terms=0",
                            });
    REQUIRE((initial.find("gate_index=") == std::string::npos));

    const Circuit circuit{
        1,
        BasisState::zero(1),
        {
            PauliRotationOperation{Word::from_string("Y"), 0.4},
            PauliRotationOperation{Word::from_string("X"), 0.3},
        },
    };
    const Observable observable_z{term("Z", 1.0)};
    options.max_terms = 2;
    for (const auto storage : {0, 1}) {
        const auto message = resource_message([&] {
            if (storage == 0) {
                static_cast<void>(propagate<HashPauliSum<Word>>(circuit, observable_z, options));
            } else {
                static_cast<void>(propagate<SortedPauliSum<Word>>(circuit, observable_z, options));
            }
        });
        CAPTURE(storage);
        require_resource_fields(message, "Propagation exceeded max_terms before expansion: ",
                                {
                                    "candidates=3",
                                    "limit=2",
                                    "gate_index=0",
                                    "reverse_index=1",
                                    "gates=2",
                                    "current_terms=2",
                                    "peak_terms=2",
                                    "generated_terms=2",
                                });
    }
}

TEST_CASE("Resource errors retain contribution and workspace accounting", "[T12][T78]") {
    const Circuit empty{1, BasisState::zero(1), {}};
    PropagationOptions options;
    options.max_input_contributions = 1;
    const Observable duplicate{term("Z", 1.0), term("Z", 1.0)};
    const auto observable_error =
        resource_message([&] { static_cast<void>(propagate(empty, duplicate, options)); });
    require_resource_fields(observable_error, "Observable exceeded max_input_contributions: ",
                            {"contributions=2", "limit=1"});

    WorkspaceResource workspace{24};
    std::pmr::vector<std::byte> live{&workspace};
    live.resize(16);
    std::pmr::vector<std::byte> denied{&workspace};
    const auto workspace_error = resource_message([&] { denied.resize(9); });
    require_resource_fields(workspace_error, "Execution exceeded max_workspace_bytes: ",
                            {"requested=9", "live=16", "limit=24"});
    REQUIRE((workspace.peak_bytes() == 16));
    denied.resize(8);
    REQUIRE((workspace.peak_bytes() == 24));
}

TEST_CASE("Serialized no-ops skip truncation but zero rotations apply it", "[T11]") {
    PropagationOptions options;
    options.min_abs_coeff = 0.1;
    const Observable observable{term("Z", 0.05)};
    const Circuit noops{1, BasisState::zero(1), {IdentityOperation{}, GlobalPhaseOperation{}}};
    REQUIRE((propagate(noops, observable, options).terms.size() == 1));
    const Circuit zero_rotation{
        1,
        BasisState::zero(1),
        {
            PauliRotationOperation{Word::from_string("X"), 0.0},
        },
    };
    REQUIRE((propagate(zero_rotation, observable, options).terms.empty()));
    const Circuit identity_rotation{
        1,
        BasisState::zero(1),
        {
            PauliRotationOperation{Word::from_string("I"), 0.4},
        },
    };
    REQUIRE((propagate(identity_rotation, observable, options).terms.empty()));
}

struct JuliaStep {
    std::size_t gate_index;
    Observable merged;
    std::vector<bool> mask;
    Observable retained;
    Scalar expectation;
};
struct JuliaCase {
    std::string_view id;
    Circuit circuit;
    Observable observable;
    Observable canonical_initial;
    Scalar threshold;
    std::optional<std::uint32_t> max_weight;
    std::vector<JuliaStep> steps;
    Observable final_terms;
    Scalar final_expectation;
    Observable native_final_terms;
    Scalar native_expectation;
    bool native_agrees;
};

void require_terms_close(const Observable& actual, const Observable& expected) {
    REQUIRE((actual.size() == expected.size()));
    for (const auto& item : expected) {
        CAPTURE(item.word.to_string());
        const auto found =
            std::find_if(actual.begin(), actual.end(),
                         [&item](const auto& candidate) { return candidate.word == item.word; });
        REQUIRE((found != actual.end()));
        REQUIRE((found->coeff == Catch::Approx(item.coeff).margin(1e-12).epsilon(1e-10)));
    }
}

// Catch2 assertion macros expand to nested control flow.
// NOLINTNEXTLINE(readability-function-cognitive-complexity)
template <typename Sum> void check_julia_propagation(const JuliaCase& fixture) {
    CAPTURE(fixture.id);
    const Circuit empty{fixture.circuit.num_wires, fixture.circuit.initial_state, {}};
    auto current = propagate<Sum>(empty, fixture.observable).terms;
    require_terms_close(current, fixture.canonical_initial);
    PropagationOptions options;
    options.min_abs_coeff = fixture.threshold;
    options.max_weight = fixture.max_weight;
    Scalar discarded_l1 = 0.0;

    for (const auto& step : fixture.steps) {
        CAPTURE(step.gate_index);
        const Circuit one_gate{
            empty.num_wires,
            empty.initial_state,
            {fixture.circuit.gates.at(step.gate_index)},
        };
        const auto merged = propagate<Sum>(one_gate, current);
        require_terms_close(merged.terms, step.merged);
        const auto retained = propagate<Sum>(one_gate, current, options);
        require_terms_close(retained.terms, step.retained);
        Scalar step_l1 = 0.0;
        Scalar l2_squared = 0.0;
        std::size_t discarded = 0;
        for (std::size_t index = 0; index < step.mask.size(); ++index) {
            const auto& item = step.merged[index];
            const auto has_word =
                std::ranges::any_of(retained.terms, [&item](const auto& candidate) {
                    return candidate.word == item.word;
                });
            REQUIRE((has_word == step.mask[index]));
            if (!step.mask[index]) {
                step_l1 += std::abs(item.coeff);
                l2_squared += item.coeff * item.coeff;
                ++discarded;
            }
        }
        CHECK((retained.stats.discarded_terms == discarded));
        CHECK((retained.stats.discarded_l1 == Catch::Approx(step_l1).margin(1e-12)));
        CHECK((retained.stats.discarded_l2_squared == Catch::Approx(l2_squared).margin(1e-12)));
        CHECK(
            (retained.expectation == Catch::Approx(step.expectation).margin(1e-10).epsilon(1e-9)));
        discarded_l1 += step_l1;
        current = retained.terms;
    }
    const auto full = propagate<Sum>(fixture.circuit, fixture.observable, options);
    const auto exact = propagate<Sum>(fixture.circuit, fixture.observable);
    require_terms_close(full.terms, fixture.final_terms);
    require_terms_close(full.terms, current);
    CHECK(
        (full.expectation == Catch::Approx(fixture.final_expectation).margin(1e-10).epsilon(1e-9)));
    CHECK((full.stats.discarded_l1 == Catch::Approx(discarded_l1).margin(1e-12)));
    CHECK((std::abs(exact.expectation - full.expectation) <= discarded_l1 + 1e-10));

    if (fixture.id == "clifford-shortcut") {
        CHECK(full.terms.empty());
        CHECK((full.expectation == 0.0));
        require_terms_close(fixture.native_final_terms, {term("Z", 0.05)});
        CHECK((fixture.native_expectation == Catch::Approx(0.05)));
    }
    if (fixture.id == "sx-lowering-shortcut") {
        CHECK(full.terms.empty());
        CHECK((full.expectation == 0.0));
        require_terms_close(fixture.native_final_terms, {term("Z", -0.05)});
        CHECK((fixture.native_expectation == Catch::Approx(-0.05)));
    }
    if (fixture.native_agrees) {
        require_terms_close(full.terms, fixture.native_final_terms);
        CHECK((full.expectation == Catch::Approx(fixture.native_expectation).margin(1e-10)));
    }
}

TEST_CASE("Checked-in Julia JSON drives every reverse propagation step", "[T09][T10][T11][T13]") {
#include "generated/julia_propagation.inc"
    for (const auto& fixture : julia_cases) {
        check_julia_propagation<HashPauliSum<Word>>(fixture);
        check_julia_propagation<SortedPauliSum<Word>>(fixture);
    }
}

TEST_CASE("Backends agree on cross-limb propagation and diagnostics", "[T09][T12]") {
    const Circuit circuit{
        65,
        BasisState::zero(65),
        {
            CliffordOperation{
                CliffordGate::H,
                {64},
            },
            PauliRotationOperation{Word::from_string(std::string(64, 'I') + "X"), 0.4},
        },
    };
    const Observable observable{
        term(std::string(64, 'I') + "Z", 0.5),
        term(std::string(64, 'I') + "Z", -0.1),
        term(std::string(63, 'I') + "XZ", 0.02),
    };
    PropagationOptions options;
    options.min_abs_coeff = 0.05;
    const auto hashed = propagate<HashPauliSum<Word>>(circuit, observable, options);
    const auto sorted = propagate<SortedPauliSum<Word>>(circuit, observable, options);
    require_terms_close(hashed.terms, sorted.terms);
    REQUIRE((hashed.expectation == Catch::Approx(sorted.expectation).margin(1e-12)));
    REQUIRE((hashed.stats.generated_terms == sorted.stats.generated_terms));
    REQUIRE((hashed.stats.merged_terms == sorted.stats.merged_terms));
    REQUIRE((hashed.stats.discarded_terms == sorted.stats.discarded_terms));
    REQUIRE((hashed.stats.discarded_l1 == Catch::Approx(sorted.stats.discarded_l1).margin(1e-12)));
}

TEST_CASE("Cross-limb CNOT has an independent parity expectation", "[T07][T09][T13]") {
    const std::array<Wire, 1> one_wires{63};
    const Circuit circuit{
        65,
        BasisState::from_one_wires(65, one_wires),
        {
            CliffordOperation{
                CliffordGate::CNOT,
                {63, 64},
            },
        },
    };
    auto target_z = std::string(65, 'I');
    target_z[64] = 'Z';
    auto expected_word = target_z;
    expected_word[63] = 'Z';
    const auto result = propagate(circuit, Observable{term(target_z, 1.0)});
    REQUIRE((result.terms.size() == 1));
    REQUIRE((result.terms[0].word.to_string() == expected_word));
    REQUIRE((result.expectation == Catch::Approx(-1.0)));
}

void require_stats_close(const PropagationStats& lhs, const PropagationStats& rhs) {
    REQUIRE((lhs.generated_terms == rhs.generated_terms));
    REQUIRE((lhs.merged_terms == rhs.merged_terms));
    REQUIRE((lhs.discarded_terms == rhs.discarded_terms));
    REQUIRE((lhs.peak_terms == rhs.peak_terms));
    REQUIRE((lhs.discarded_l1 == Catch::Approx(rhs.discarded_l1).margin(1e-11)));
    REQUIRE((lhs.discarded_l2_squared == Catch::Approx(rhs.discarded_l2_squared).margin(1e-11)));
}

// Catch2 assertion macros inside three bounded loops inflate the reported complexity.
// NOLINTNEXTLINE(readability-function-cognitive-complexity)
TEST_CASE("Multiple seeds compare propagation backends and dense expectations", "[T09][T11]") {
    for (const std::uint32_t seed : {0x434c4946U, 0x5041554cU, 0x512024U}) {
        std::mt19937 generator{seed}; // NOLINT(bugprone-random-generator-seed)
        for (std::uint32_t wires = 2; wires <= 10; ++wires) {
            CAPTURE(seed, wires);
            const Circuit circuit{
                wires,
                random_basis_state(wires, generator),
                random_gates(wires, generator),
            };
            auto observable = random_observable(wires, generator);
            // A local identity term guarantees a nonzero exact expectation without
            // relying on the random high-weight support overlapping the state.
            observable.push_back({Word{wires}, 2.0});
            const auto dense = dense_expectation(simulate_state(circuit), observable);
            const auto exact_hash = propagate<HashPauliSum<Word>>(circuit, observable);
            const auto exact_sorted = propagate<SortedPauliSum<Word>>(circuit, observable);
            REQUIRE((exact_hash.expectation == Catch::Approx(dense).margin(1e-10)));
            require_terms_close(exact_hash.terms, exact_sorted.terms);
            require_stats_close(exact_hash.stats, exact_sorted.stats);
            for (const Scalar threshold : {0.01, 0.1, 0.2}) {
                CAPTURE(threshold);
                PropagationOptions options;
                options.min_abs_coeff = threshold;
                const auto hashed = propagate<HashPauliSum<Word>>(circuit, observable, options);
                const auto sorted = propagate<SortedPauliSum<Word>>(circuit, observable, options);
                require_terms_close(hashed.terms, sorted.terms);
                require_stats_close(hashed.stats, sorted.stats);
                REQUIRE(
                    (std::abs(dense - hashed.expectation) <= hashed.stats.discarded_l1 + 1e-10));
            }
        }
    }
}

namespace {

Observable candidate_observable(Scalar angle) {
    Observable observable;
    constexpr Wire wires = 13;
    for (unsigned index = 0; index < 8192U; ++index) {
        PropagationWord word{wires};
        const bool is_x = index % 2U == 0;
        word.set(0, is_x ? Pauli::X : Pauli::Z);
        for (Wire wire = 1; wire < wires; ++wire) {
            if ((index & (1U << wire)) != 0U) {
                word.set(wire, Pauli::Z);
            }
        }
        // X/Z partners sort into separate ranges. The Y rotation cancels
        // their X output, while the small pairs exercise truncation.
        const auto scale = ((index / 2U) % 3U == 0) ? 0.02 : 1.0;
        observable.push_back({word, scale * (is_x ? std::sin(angle) : std::cos(angle))});
    }
    return observable;
}

auto propagation_statistics(const PropagationStats& stats) {
    return std::tie(stats.discarded_l1, stats.discarded_l2_squared, stats.peak_terms,
                    stats.generated_terms, stats.merged_terms, stats.discarded_terms);
}

template <typename Terms> void require_same_sequence(const Terms& actual, const Terms& expected) {
    REQUIRE((actual.size() == expected.size()));
    for (std::size_t index = 0; index < expected.size(); ++index) {
        REQUIRE((actual[index].word == expected[index].word));
        REQUIRE((actual[index].coeff == expected[index].coeff));
    }
}

template <typename Sum>
void require_candidate_result(const Circuit& circuit, const Observable& observable,
                              const PropagationOptions& options, const PropagationResult& serial,
                              std::size_t threads) {
    constexpr std::size_t budget = std::size_t{16} * 1024 * 1024;
    WorkspaceResource workspace{budget};
    const auto [sum, stats] = propagation_detail::propagate_sum<Sum, PropagationWord>(
        circuit, observable, options, &workspace, threads);
    const auto terms = sum.snapshot_terms();
    require_same_sequence(terms, serial.terms);
    CHECK((propagation_detail::overlap<PropagationWord>(terms, circuit.initial_state) ==
           serial.expectation));
    CHECK((propagation_statistics(stats) == propagation_statistics(serial.stats)));
    CHECK((workspace.peak_bytes() <= budget));
}

} // namespace

TEMPLATE_TEST_CASE("Candidate workers preserve terms and all propagation statistics", "[T32]",
                   HashPauliSum<PropagationWord>, SortedPauliSum<PropagationWord>) {
    constexpr Scalar angle = 0.4;
    const auto generator = PropagationWord::from_string("YIIIIIIIIIIII");
    const Circuit circuit{13, BasisState::zero(13), {PauliRotationOperation{generator, angle}}};
    const auto observable = candidate_observable(angle);
    PropagationOptions options;
    options.min_abs_coeff = 0.07;
    options.max_weight = 7;
    options.max_terms = 20'000;
    const auto serial = propagate<TestType>(circuit, observable, options);
    REQUIRE((serial.stats.merged_terms > 8192));
    REQUIRE((serial.stats.discarded_terms > 0));
    // In particular, the tracked PMR Sorted sort and untracked std::stable_sort agree.
    for (const std::size_t threads : {1, 2, 4, 8}) {
        for (int repeat = 0; repeat < 2; ++repeat) {
            CAPTURE(threads, repeat);
            require_candidate_result<TestType>(circuit, observable, options, serial, threads);
        }
    }
}

TEST_CASE("Candidate chunk allocations obey the shared budget and release on error", "[T33]") {
    constexpr Scalar angle = 0.4;
    const Operation gate =
        PauliRotationOperation{PropagationWord::from_string("YIIIIIIIIIIII"), angle};
    const auto observable = candidate_observable(angle);
    const auto trig = propagation_detail::prepare_trig(gate);
    constexpr std::size_t budget = 4096;
    WorkspaceResource workspace{budget};
    const auto run = [&](std::span<const Term<PropagationWord>> terms) {
        propagation_detail::generate_candidates<PropagationWord>(
            gate, terms, trig, [](const auto&) {}, &workspace, false, 4);
    };
    REQUIRE_THROWS_AS(run(observable), ResourceLimitError);
    REQUIRE((workspace.peak_bytes() > 0));
    REQUIRE((workspace.peak_bytes() <= budget));

    // Reserving the entire budget on the same resource proves nothing leaked
    // from the partial worker allocations after the exception.
    std::pmr::vector<std::byte> retry{&workspace};
    retry.resize(budget);
    CHECK((workspace.peak_bytes() == budget));
}

namespace {

constexpr Wire cross_chunk_wires = 14;

Observable end_chunk_partners(Scalar angle) {
    constexpr auto wires = cross_chunk_wires;
    constexpr unsigned count = 8192;
    PropagationWord first{wires};
    first.set(0, Pauli::Z);
    PropagationWord last{wires};
    last.set(0, Pauli::X);
    Observable observable{{first, std::cos(angle)}};
    observable.reserve(count);
    for (unsigned index = 1; index < count - 1; ++index) {
        PropagationWord word{wires};
        for (Wire wire = 1; wire < wires; ++wire) {
            if ((index & (1U << (wire - 1U))) != 0U) {
                word.set(wire, Pauli::Z);
            }
        }
        observable.push_back({word, 0.125});
    }
    observable.push_back({last, std::sin(angle)});
    return observable;
}

void require_end_chunk_cancellation(const Observable& observable, const PropagationResult& result) {
    const auto less = [](const auto& lhs, const auto& rhs) { return lhs.word < rhs.word; };
    REQUIRE(std::ranges::is_sorted(observable, less));
    REQUIRE((result.terms.size() == observable.size() - 1));
    REQUIRE((std::tie(result.stats.generated_terms, result.stats.merged_terms,
                      result.stats.discarded_terms) ==
             std::tuple{observable.size() + 2, std::size_t{3}, std::size_t{0}}));
    REQUIRE(std::ranges::none_of(
        result.terms, [&](const auto& term) { return term.word == observable.back().word; }));
}

} // namespace

TEMPLATE_TEST_CASE("Candidate workers cancel the same output word across the first and last chunks",
                   "[T32]", HashPauliSum<PropagationWord>, SortedPauliSum<PropagationWord>) {
    constexpr auto wires = cross_chunk_wires;
    constexpr Scalar angle = 0.4;
    PropagationWord generator{wires};
    generator.set(0, Pauli::Y);
    const Circuit circuit{
        wires,
        BasisState::zero(wires),
        {PauliRotationOperation{generator, angle}},
    };
    const auto observable = end_chunk_partners(angle);
    const PropagationOptions options;
    const auto serial = propagate<TestType>(circuit, observable, options);
    // The unique X0 and Z0 are the two ends of canonical order and are in
    // different workers for every parallel partition. X0 must cancel at merge.
    require_end_chunk_cancellation(observable, serial);
    for (const std::size_t threads : {1, 2, 4, 8}) {
        for (int repeat = 0; repeat < 3; ++repeat) {
            CAPTURE(threads, repeat);
            require_candidate_result<TestType>(circuit, observable, options, serial, threads);
        }
    }
}

namespace {

struct ChannelMapCase {
    NoiseChannel channel;
    Scalar probability;
    std::array<Scalar, 4> diagonal;
    Scalar identity_shift;
};

void require_channel_image(const ChannelMapCase& fixture, std::size_t factor) {
    constexpr std::array factors{"YI", "YX", "YY", "YZ"};
    const Circuit circuit{
        2,
        BasisState::zero(2),
        {SingleWireChannel{1, fixture.channel, fixture.probability}},
    };
    const auto result = propagate(circuit, Observable{term(factors.at(factor), 1.0)});
    const auto diagonal = fixture.diagonal.at(factor);
    const auto shift = factor == 3 ? fixture.identity_shift : 0.0;
    const auto count =
        static_cast<std::size_t>(diagonal != 0.0) + static_cast<std::size_t>(shift != 0.0);
    REQUIRE((result.terms.size() == count));
    REQUIRE((result.stats.generated_terms == count));
    REQUIRE((result.stats.merged_terms == 0));
    REQUIRE((result.stats.discarded_terms == 0));
    require_term(result, factors.at(factor), diagonal);
    if (factor != 0) {
        require_term(result, "YI", shift);
    }
}

template <typename Sum> void require_m9_channel_images(const ChannelMapCase& fixture, Wire wire) {
    constexpr std::array factors{Pauli::I, Pauli::X, Pauli::Y, Pauli::Z};
    const auto width = static_cast<Wire>(wire + 1U);
    const Circuit circuit{
        width,
        BasisState::zero(width),
        {SingleWireChannel{wire, fixture.channel, fixture.probability}},
    };
    for (std::size_t index = 0; index < factors.size(); ++index) {
        CAPTURE(wire, fixture.channel, fixture.probability, index);
        Word word{width};
        word.set(static_cast<Wire>(wire - 1U), Pauli::Y);
        word.set(wire, factors.at(index));
        const auto result = propagate<Sum>(circuit, Observable{{word, 1.0}});
        const auto expected = fixture.diagonal.at(index);
        const auto count = static_cast<std::size_t>(expected != 0.0);
        REQUIRE((result.stats.generated_terms == count));
        REQUIRE((result.terms.size() == count));
        require_term(result, word.to_string(), expected);
    }
}

Observable m9_candidate_observable() {
    constexpr Wire width = 13;
    constexpr Wire target = 12;
    constexpr std::size_t spectator_words = 1024;
    constexpr std::array factors{Pauli::I, Pauli::X, Pauli::Y, Pauli::Z};
    Observable observable;
    observable.reserve(spectator_words * factors.size());
    for (std::size_t bits = 0; bits < spectator_words; ++bits) {
        Word word{width};
        for (Wire wire = 0; wire < 10; ++wire) {
            if ((bits & (1U << wire)) != 0U) {
                word.set(wire, Pauli::Z);
            }
        }
        const auto coefficient = bits % 2U == 0 ? 0.25 : 0.125;
        for (const auto factor : factors) {
            word.set(target, factor);
            observable.push_back({word, coefficient});
        }
    }
    return observable;
}

Observable channel_collision_observable() {
    constexpr Wire wires = 13;
    constexpr std::size_t spectators = 2048;
    Observable observable;
    observable.reserve(2U * spectators);
    for (std::size_t mask = 0; mask < spectators; ++mask) {
        Word word{wires};
        for (Wire wire = 0; wire < 11; ++wire) {
            if ((mask & (1U << wire)) != 0U) {
                word.set(wire, Pauli::Z);
            }
        }
        observable.push_back({word, -0.25});
        word.set(12, Pauli::Z);
        observable.push_back({word, 1.0});
    }
    return observable;
}

} // namespace

TEST_CASE("Fixed channels map every local Pauli and preserve the spectator", "[T37]") {
    using enum NoiseChannel;
    const std::array fixtures{
        ChannelMapCase{Depolarizing, 0.0, {1.0, 1.0, 1.0, 1.0}, 0.0},
        ChannelMapCase{Depolarizing, 0.25, {1.0, 2.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0}, 0.0},
        ChannelMapCase{Depolarizing, 0.75, {1.0, 0.0, 0.0, 0.0}, 0.0},
        ChannelMapCase{Depolarizing, 1.0, {1.0, -1.0 / 3.0, -1.0 / 3.0, -1.0 / 3.0}, 0.0},
        ChannelMapCase{AmplitudeDamping, 0.0, {1.0, 1.0, 1.0, 1.0}, 0.0},
        ChannelMapCase{
            AmplitudeDamping,
            0.25,
            {1.0, 0.8660254037844386, 0.8660254037844386, 0.75},
            0.25,
        },
        ChannelMapCase{AmplitudeDamping, 0.75, {1.0, 0.5, 0.5, 0.25}, 0.75},
        ChannelMapCase{AmplitudeDamping, 1.0, {1.0, 0.0, 0.0, 0.0}, 1.0},
    };
    for (const auto& fixture : fixtures) {
        for (std::size_t factor = 0; factor < fixture.diagonal.size(); ++factor) {
            CAPTURE(fixture.channel, fixture.probability, factor);
            require_channel_image(fixture, factor);
        }
    }
}

TEMPLATE_TEST_CASE("M9 channels preserve scaled Pauli images across limb boundaries", "[T45]",
                   HashPauliSum<Word>, SortedPauliSum<Word>) {
    using enum NoiseChannel;
    constexpr std::array fixtures{
        ChannelMapCase{BitFlip, 0.0, {1.0, 1.0, 1.0, 1.0}, 0.0},
        ChannelMapCase{BitFlip, 0.25, {1.0, 1.0, 0.5, 0.5}, 0.0},
        ChannelMapCase{BitFlip, 0.5, {1.0, 1.0, 0.0, 0.0}, 0.0},
        ChannelMapCase{BitFlip, 1.0, {1.0, 1.0, -1.0, -1.0}, 0.0},
        ChannelMapCase{PhaseFlip, 0.0, {1.0, 1.0, 1.0, 1.0}, 0.0},
        ChannelMapCase{PhaseFlip, 0.25, {1.0, 0.5, 0.5, 1.0}, 0.0},
        ChannelMapCase{PhaseFlip, 0.5, {1.0, 0.0, 0.0, 1.0}, 0.0},
        ChannelMapCase{PhaseFlip, 1.0, {1.0, -1.0, -1.0, 1.0}, 0.0},
        ChannelMapCase{PhaseDamping, 0.0, {1.0, 1.0, 1.0, 1.0}, 0.0},
        ChannelMapCase{PhaseDamping, 0.25, {1.0, 0.8660254037844386, 0.8660254037844386, 1.0}, 0.0},
        ChannelMapCase{PhaseDamping, 0.5, {1.0, 0.7071067811865476, 0.7071067811865476, 1.0}, 0.0},
        ChannelMapCase{PhaseDamping, 0.75, {1.0, 0.5, 0.5, 1.0}, 0.0},
        ChannelMapCase{PhaseDamping, 1.0, {1.0, 0.0, 0.0, 1.0}, 0.0},
    };
    for (const auto& fixture : fixtures) {
        for (const Wire wire : std::array<Wire, 3>{64, 128, 256}) {
            require_m9_channel_images<TestType>(fixture, wire);
        }
    }
}

TEMPLATE_TEST_CASE("Damping keeps terms at both truncation thresholds", "[T37][T39]",
                   HashPauliSum<Word>, SortedPauliSum<Word>) {
    const Circuit circuit{
        2,
        BasisState::zero(2),
        {SingleWireChannel{1, NoiseChannel::AmplitudeDamping, 0.25}},
    };
    PropagationOptions options;
    options.min_abs_coeff = 0.125;
    options.max_weight = 1;
    const auto result = propagate<TestType>(circuit, Observable{term("ZZ", 0.5)}, options);
    require_term(result, "ZI", 0.125);
    REQUIRE((result.stats.generated_terms == 2));
    REQUIRE((result.stats.discarded_terms == 1));
    REQUIRE((result.stats.discarded_l1 == 0.375));
    REQUIRE((result.stats.discarded_l2_squared == 0.140625));
    const Observable collision{term("ZZ", 0.25), term("ZI", 0.0625)};
    const auto merged = propagate<TestType>(circuit, collision, options);
    require_term(merged, "ZI", 0.125);
    REQUIRE((merged.stats.merged_terms == 1));
}

TEMPLATE_TEST_CASE("Channel-generated collisions preserve counts across candidate workers",
                   "[T37][T39]", HashPauliSum<Word>, SortedPauliSum<Word>) {
    const Circuit circuit{
        13,
        BasisState::zero(13),
        {SingleWireChannel{12, NoiseChannel::AmplitudeDamping, 0.25}},
    };
    const auto observable = channel_collision_observable();
    PropagationOptions options;
    options.min_abs_coeff = 0.8;
    options.max_terms = 6144;
    const auto serial = propagate<TestType>(circuit, observable, options);
    REQUIRE(serial.terms.empty());
    REQUIRE((propagation_statistics(serial.stats) ==
             std::tuple{1536.0, 1152.0, 4096, 6144, 4096, 2048}));
    for (const std::size_t threads : {1, 2, 4, 8}) {
        CAPTURE(threads);
        require_candidate_result<TestType>(circuit, observable, options, serial, threads);
    }
    options.max_terms = 6143;
    REQUIRE_THROWS_AS(propagate<TestType>(circuit, observable, options), ResourceLimitError);
}

TEMPLATE_TEST_CASE("M9 active candidate workers preserve strict zeros and pruning", "[T48]",
                   HashPauliSum<Word>, SortedPauliSum<Word>) {
    using enum NoiseChannel;
    const auto observable = m9_candidate_observable();
    PropagationOptions options;
    options.min_abs_coeff = 0.25;
    options.max_terms = observable.size();
    const std::array channels{
        SingleWireChannel{12, BitFlip, 0.5},
        SingleWireChannel{12, PhaseFlip, 0.5},
        SingleWireChannel{12, PhaseDamping, 1.0},
    };
    for (std::size_t index = 0; index < channels.size(); ++index) {
        CAPTURE(index);
        const Circuit circuit{
            13,
            BasisState::zero(13),
            {channels.at(index)},
        };
        const auto serial = propagate<TestType>(circuit, observable, options);
        REQUIRE((serial.terms.size() == 1024));
        REQUIRE(
            (propagation_statistics(serial.stats) == std::tuple{128.0, 16.0, 4096, 2048, 0, 1024}));
        for (const std::size_t threads : {1, 2, 4, 8}) {
            CAPTURE(threads);
            require_candidate_result<TestType>(circuit, observable, options, serial, threads);
        }
    }
}

TEST_CASE("Correlated XX preserves zero primals with a nonzero map", "[T55]") {
    using Word = PauliWord<2>;
    Word single{65};
    single.set(64, Pauli::Z);
    auto parity = single;
    parity.set(63, Pauli::Z);
    const auto channel = CorrelatedXXFlip{{64, 63}, 0.5};
    const auto emitted = [&](const CorrelatedXXFlip& operation, const Word& word) {
        std::vector<Term<Word>> result;
        operation.visit_expansion(Term{word, 0.0},
                                  [&](const auto& item) { result.push_back(item); });
        return result;
    };
    CHECK(emitted(channel, single).empty());
    require_same_sequence(emitted(channel, parity), std::vector{Term{parity, 0.0}});
    require_same_sequence(emitted(CorrelatedXXFlip{{64, 63}, 0.25}, single),
                          std::vector{Term{single, 0.0}});
}

TEST_CASE("Correlated XX counts only nonzero candidates", "[T55][T57]") {
    using Word = PauliWord<2>;
    Word single{65};
    single.set(64, Pauli::Z);
    auto parity = single;
    parity.set(63, Pauli::Z);
    const BasicCircuit<Word> circuit{65, BasisState::zero(65), {CorrelatedXXFlip{{64, 63}, 0.5}}};
    const std::array input{Term{single, 1.0}, Term{parity, 0.5}};
    const auto result = propagation_detail::propagate_sum<HashPauliSum<Word>, Word>(
        circuit, input, {}, std::pmr::get_default_resource(), 1);
    CHECK((result.first.size() == 1));
    CHECK((result.first.find(parity) == 0.5));
    CHECK((result.second.generated_terms == 1));
}

namespace {

template <typename Sum>
void check_correlated_xx_word(const BasicCircuit<PropagationWord>& circuit,
                              const PropagationWord& word, Scalar expected) {
    const std::array input{Term{word, 1.0}};
    const auto [sum, stats] = propagation_detail::propagate_sum<Sum, PropagationWord>(
        circuit, input, {}, std::pmr::get_default_resource(), 1);
    CHECK((sum.size() == static_cast<std::size_t>(expected != 0.0)));
    CHECK((sum.find(word) == expected));
    CHECK((stats.generated_terms == sum.size()));
}

template <typename Sum>
void check_correlated_xx_map(const std::array<Wire, 2>& wires, Scalar probability) {
    constexpr Wire width = 129;
    constexpr std::array factors{Pauli::I, Pauli::X, Pauli::Y, Pauli::Z};
    constexpr std::array sign{1, 1, -1, -1};
    const Circuit circuit{width, BasisState::zero(width), {CorrelatedXXFlip{wires, probability}}};
    for (std::size_t first = 0; first < factors.size(); ++first) {
        for (std::size_t second = 0; second < factors.size(); ++second) {
            PropagationWord word{width};
            word.set(4, Pauli::Y);
            word.set(wires[0], factors[first]);
            word.set(wires[1], factors[second]);
            check_correlated_xx_word<Sum>(
                circuit, word, (1.0 - probability) + (probability * sign[first] * sign[second]));
        }
    }
}

} // namespace

TEMPLATE_TEST_CASE("Correlated XX preserves the whole Pauli word and signed coefficient", "[T55]",
                   HashPauliSum<PropagationWord>, SortedPauliSum<PropagationWord>) {
    for (const auto probability : {0.0, 0.25, 0.5, 1.0}) {
        check_correlated_xx_map<TestType>({0, 128}, probability);
        check_correlated_xx_map<TestType>({128, 0}, probability);
    }
}
