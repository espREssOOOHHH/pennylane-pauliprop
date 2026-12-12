#ifndef PENNYLANE_PAULIPROP_KERNELS_CORRELATED_XX_FLIP_HPP
#define PENNYLANE_PAULIPROP_KERNELS_CORRELATED_XX_FLIP_HPP

#include <pauliprop/storage/pauli_sum.hpp>

#include <array>
#include <cmath>
#include <stdexcept>

namespace pauliprop {

class CorrelatedXXFlip {
  public:
    CorrelatedXXFlip(std::array<Wire, 2> wires, Scalar probability) : wires_{wires} {
        if (wires_[0] == wires_[1]) {
            throw std::invalid_argument("Correlated XX flip requires distinct wires");
        }
        if (!std::isfinite(probability) || probability < 0.0 || probability > 1.0) {
            throw std::invalid_argument("Noise probability must be finite and in [0, 1]");
        }
        scale_ = 1.0 - (2.0 * probability);
    }

    [[nodiscard]] const std::array<Wire, 2>& wires() const noexcept { return wires_; }

    template <typename Word, typename Emit>
    void visit_expansion(const Term<Word>& term, Emit&& emit) const {
        const auto first = term.word.at(wires_[0]);
        const auto second = term.word.at(wires_[1]);
        const auto anticommutes_with_x = [](Pauli factor) {
            return factor == Pauli::Y || factor == Pauli::Z;
        };
        if (anticommutes_with_x(first) == anticommutes_with_x(second)) {
            emit(term);
        } else if (scale_ != 0.0) {
            // A nonzero map also carries structurally reachable zero primal terms.
            emit(Term<Word>{term.word, term.coeff * scale_});
        }
    }

  private:
    std::array<Wire, 2> wires_;
    Scalar scale_;
};

} // namespace pauliprop

#endif // PENNYLANE_PAULIPROP_KERNELS_CORRELATED_XX_FLIP_HPP
