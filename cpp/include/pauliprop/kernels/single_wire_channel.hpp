#ifndef PENNYLANE_PAULIPROP_KERNELS_SINGLE_WIRE_CHANNEL_HPP
#define PENNYLANE_PAULIPROP_KERNELS_SINGLE_WIRE_CHANNEL_HPP

#include <pauliprop/storage/pauli_sum.hpp>

#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace pauliprop {

enum class NoiseChannel : std::uint8_t { Depolarizing, AmplitudeDamping };

class SingleWireChannel {
  public:
    SingleWireChannel(Wire wire, NoiseChannel channel, Scalar probability) : wire_{wire} {
        if (!std::isfinite(probability) || probability < 0.0 || probability > 1.0) {
            throw std::invalid_argument("Noise probability must be finite and in [0, 1]");
        }
        switch (channel) {
        case NoiseChannel::Depolarizing:
            longitudinal_ = 1.0 - ((4.0 * probability) / 3.0);
            transverse_ = longitudinal_;
            break;
        case NoiseChannel::AmplitudeDamping:
            longitudinal_ = 1.0 - probability;
            transverse_ = std::sqrt(longitudinal_);
            identity_shift_ = probability;
            break;
        default:
            throw std::invalid_argument("Invalid noise channel");
        }
    }

    [[nodiscard]] Wire wire() const noexcept { return wire_; }

    // The dual channel fixes I and can map Z to an additional identity factor.
    // Skip structurally absent branches, while retaining nonzero maps of zero coefficients.
    template <typename Word, typename Emit>
    void visit_expansion(const Term<Word>& term, Emit&& emit) const {
        const auto factor = term.word.at(wire_);
        if (factor == Pauli::I) {
            emit(term);
            return;
        }
        const auto scale = factor == Pauli::Z ? longitudinal_ : transverse_;
        if (scale != 0.0) {
            emit(Term<Word>{term.word, term.coeff * scale});
        }
        if (factor == Pauli::Z && identity_shift_ != 0.0) {
            auto word = term.word;
            word.set(wire_, Pauli::I);
            emit(Term<Word>{word, term.coeff * identity_shift_});
        }
    }

  private:
    Wire wire_;
    Scalar transverse_ = 0.0;
    Scalar longitudinal_ = 0.0;
    Scalar identity_shift_ = 0.0;
};

} // namespace pauliprop

#endif // PENNYLANE_PAULIPROP_KERNELS_SINGLE_WIRE_CHANNEL_HPP
