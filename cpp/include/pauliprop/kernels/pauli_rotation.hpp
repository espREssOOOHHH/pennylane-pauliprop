#ifndef PENNYLANE_PAULIPROP_KERNELS_PAULI_ROTATION_HPP
#define PENNYLANE_PAULIPROP_KERNELS_PAULI_ROTATION_HPP

#include <pauliprop/storage/pauli_sum.hpp>

#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace pauliprop {

template <typename Word> struct PauliRotationExpansion {
    std::array<Term<Word>, 2> terms;
    std::size_t size;
};

namespace rotation_detail {

template <typename Word>
[[nodiscard]] PauliRotationExpansion<Word> apply_precomputed_rotation(const Term<Word>& term,
                                                                      const Word& generator,
                                                                      Scalar cosine, Scalar sine) {
    if (term.word.num_wires() != generator.num_wires()) {
        throw std::invalid_argument("Pauli rotation words must have the same wire count");
    }
    if (!std::isfinite(term.coeff) || !std::isfinite(cosine) || !std::isfinite(sine)) {
        throw std::invalid_argument("Pauli rotation coefficients must be finite");
    }
    if (commutes(term.word, generator)) {
        return {
            std::array<Term<Word>, 2>{
                Term<Word>{term.word, term.coeff},
                Term<Word>{term.word, 0.0},
            },
            1,
        };
    }

    const auto product = multiply(term.word, generator);
    Scalar product_sign = 0.0;
    if (product.phase == Phase::PlusI) {
        product_sign = 1.0;
    } else if (product.phase == Phase::MinusI) {
        product_sign = -1.0;
    } else {
        throw std::logic_error("Anticommuting Pauli products must have an imaginary phase");
    }

    const auto original_coefficient = term.coeff * cosine;
    const auto product_coefficient = term.coeff * product_sign * sine;
    if (!std::isfinite(original_coefficient) || !std::isfinite(product_coefficient)) {
        throw std::overflow_error("Pauli rotation coefficient overflowed");
    }
    return {
        std::array<Term<Word>, 2>{
            Term<Word>{term.word, original_coefficient},
            Term<Word>{product.word, product_coefficient},
        },
        2,
    };
}

} // namespace rotation_detail

// Apply U† A U for U = exp(-i angle * generator / 2). An anticommuting
// Pauli branches into at most two real Pauli terms; commuting terms are unchanged.
template <typename Word>
[[nodiscard]] PauliRotationExpansion<Word>
apply_pauli_rotation(const Term<Word>& term, const Word& generator, Scalar angle) {
    if (!std::isfinite(angle)) {
        throw std::invalid_argument("Pauli rotation angle must be finite");
    }
    return rotation_detail::apply_precomputed_rotation(term, generator, std::cos(angle),
                                                       std::sin(angle));
}

} // namespace pauliprop

#endif // PENNYLANE_PAULIPROP_KERNELS_PAULI_ROTATION_HPP
