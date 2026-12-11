#ifndef PENNYLANE_PAULIPROP_KERNELS_SINGLE_WIRE_CHANNEL_HPP
#define PENNYLANE_PAULIPROP_KERNELS_SINGLE_WIRE_CHANNEL_HPP

#include <pauliprop/storage/pauli_sum.hpp>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace pauliprop {

enum class NoiseChannel : std::uint8_t {
    Depolarizing,
    AmplitudeDamping,
    BitFlip,
    PhaseFlip,
    PhaseDamping,
};

class SingleWireChannel {
  public:
    SingleWireChannel(Wire wire, NoiseChannel channel, Scalar probability) : wire_{wire} {
        if (!std::isfinite(probability) || probability < 0.0 || probability > 1.0) {
            throw std::invalid_argument("Noise probability must be finite and in [0, 1]");
        }
        switch (channel) {
        case NoiseChannel::Depolarizing: {
            const auto scale = 1.0 - ((4.0 * probability) / 3.0);
            diagonal_ = {scale, scale, scale};
            break;
        }
        case NoiseChannel::AmplitudeDamping: {
            const auto z_scale = 1.0 - probability;
            const auto xy_scale = std::sqrt(z_scale);
            diagonal_ = {xy_scale, xy_scale, z_scale};
            identity_shift_ = probability;
            break;
        }
        case NoiseChannel::BitFlip: {
            const auto scale = 1.0 - (2.0 * probability);
            diagonal_ = {1.0, scale, scale};
            break;
        }
        case NoiseChannel::PhaseFlip: {
            const auto scale = 1.0 - (2.0 * probability);
            diagonal_ = {scale, scale, 1.0};
            break;
        }
        case NoiseChannel::PhaseDamping: {
            const auto scale = std::sqrt(1.0 - probability);
            diagonal_ = {scale, scale, 1.0};
            break;
        }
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
        const auto scale = diagonal_[static_cast<std::size_t>(factor) - 1U];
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
    // Stores the X, Y, Z scales. Identity is handled directly.
    std::array<Scalar, 3> diagonal_{};
    Scalar identity_shift_ = 0.0;
};

} // namespace pauliprop

#endif // PENNYLANE_PAULIPROP_KERNELS_SINGLE_WIRE_CHANNEL_HPP
