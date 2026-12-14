#ifndef PENNYLANE_PAULIPROP_INPUT_VJP_HPP
#define PENNYLANE_PAULIPROP_INPUT_VJP_HPP

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <memory_resource>
#include <pauliprop/propagation/propagator.hpp>
#include <span>
#include <stdexcept>
#include <vector>

namespace pauliprop::gradient_detail {

// Keep the significand within [2^-450, 2^450] or zero. Combining two
// such products cannot underflow or overflow before restoring the exponent.
// Even 512 subnormal factors fit comfortably in a signed int exponent.
struct ScaledProduct {
    Scalar fraction = 1;
    int exponent = 0;

    void multiply(Scalar factor) {
        const auto candidate = fraction * factor;
        const auto magnitude = std::abs(candidate);
        if ((magnitude >= 0x1p-450 && magnitude <= 0x1p450) || factor == 0 || fraction == 0) {
            fraction = candidate;
            return;
        }
        // Recompute from the original operands, even if the trial rounded to zero.
        int power = 0;
        const auto mantissa = std::frexp(factor, &power);
        exponent += power;
        fraction = std::frexp(fraction * mantissa, &power);
        exponent += power;
    }

    [[nodiscard]] Scalar combine(const ScaledProduct& right) const {
        const auto power = exponent + right.exponent;
        const auto product = fraction * right.fraction;
        const auto value = power == 0 ? product : std::ldexp(product, power);
        if (!std::isfinite(value) || (value == 0 && fraction != 0 && right.fraction != 0)) {
            throw std::overflow_error("Input derivative outside FP64 range");
        }
        return value;
    }
};

struct InputFactor {
    std::size_t wire;
    Scalar value;
    Scalar derivative;
    ScaledProduct left;
};

using LocalState = std::array<Scalar, 2>;

template <typename Word>
bool collect_factors(const Word& word, std::span<const LocalState> local, ScaledProduct left,
                     std::pmr::vector<InputFactor>& factors) {
    for (std::size_t limb = 0; limb < Word::limb_count; ++limb) {
        const auto xmask = word.x_masks()[limb];
        const auto zmask = word.z_masks()[limb];
        if ((xmask & zmask) != 0) {
            return false;
        }
        for (auto mask = xmask | zmask; mask != 0; mask &= mask - 1) {
            const auto bit = static_cast<std::size_t>(std::countr_zero(mask));
            const auto wire = (64 * limb) + bit;
            const auto& [axis_x, axis_z] = local[wire];
            const bool is_z = ((zmask >> bit) & 1U) != 0;
            const auto value = is_z ? axis_z : axis_x;
            factors.push_back({wire, value, is_z ? -axis_x : axis_z, left});
            left.multiply(value);
        }
    }
    return true;
}

// Caller owns validated [B,N] states and a zeroed [B,N] worker row.
// Scratch holds at most N factors, reused across samples and canonical terms.
template <typename Word>
void contract_input(std::span<const Term<Word>> terms, std::span<const LocalState> states,
                    std::span<Scalar> result, std::size_t width, const auto& weights,
                    std::pmr::memory_resource* memory) {
    if (width == 0 || states.size() % width != 0 || states.size() / width != weights.size() ||
        result.size() != states.size()) {
        throw std::invalid_argument("Invalid input contraction dimensions");
    }
    for (const auto& term : terms) {
        if (term.word.num_wires() != width) {
            throw std::invalid_argument("Input contraction width mismatch");
        }
    }
    std::pmr::vector<InputFactor> factors{memory};
    factors.reserve(width);
    for (std::size_t row = 0; row < weights.size(); ++row) {
        const auto offset = row * width;
        for (const auto& term : terms) {
            if (term.coeff == 0 || weights[row] == 0) {
                continue;
            }
            ScaledProduct left;
            left.multiply(term.coeff);
            left.multiply(weights[row]);
            factors.clear();
            if (!collect_factors(term.word, states.subspan(offset, width), left, factors)) {
                continue;
            }
            ScaledProduct right;
            for (auto iter = factors.rbegin(); iter != factors.rend(); ++iter) {
                auto partial = iter->left;
                partial.multiply(iter->derivative);
                auto& slot = result[offset + iter->wire];
                slot = detail::checked_sum(slot, partial.combine(right));
                right.multiply(iter->value);
            }
        }
    }
}

} // namespace pauliprop::gradient_detail
#endif
