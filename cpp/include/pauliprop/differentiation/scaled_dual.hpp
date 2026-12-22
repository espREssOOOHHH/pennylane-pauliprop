#ifndef PENNYLANE_PAULIPROP_SCALED_DUAL_HPP
#define PENNYLANE_PAULIPROP_SCALED_DUAL_HPP

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory_resource>
#include <pauliprop/storage/pauli_sum.hpp>
#include <stdexcept>
#include <unordered_map>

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
        if (!std::isfinite(value)) {
            throw std::overflow_error("Gradient outside FP64 range");
        }
        return value;
    }

    // Align normalized mantissas only on the exceptional scaled path.
    // The usual FP64 sum keeps its existing order and overflow checks.
    void accumulate(ScaledProduct other) {
        if (other.fraction == 0) {
            return;
        }
        if (exponent == 0 && other.exponent == 0) {
            fraction = detail::checked_sum(fraction, other.fraction);
            return;
        }
        if (fraction == 0) {
            *this = other;
        } else {
            normalize();
            other.normalize();
            const auto common = std::max(exponent, other.exponent);
            fraction = std::ldexp(fraction, exponent - common) +
                       std::ldexp(other.fraction, other.exponent - common);
            exponent = common;
            normalize();
        }
        if (exponent > std::numeric_limits<Scalar>::max_exponent) {
            throw std::overflow_error("Shared dual accumulation overflowed");
        }
    }

    void normalize() {
        int power = 0;
        fraction = std::frexp(fraction, &power);
        exponent = fraction == 0 ? 0 : exponent + power;
    }
};

// Each support word is inserted once per reverse step. A seed may be far
// below the subnormal range yet become representable after contraction.
template <typename Word> class ScaledDual {
  public:
    explicit ScaledDual(std::pmr::memory_resource* memory) : entries_{memory} {}

    void add(const Word& word, ScaledProduct value) {
        if (value.fraction != 0) {
            entries_.emplace(word, value);
        }
    }

    [[nodiscard]] ScaledProduct find(const Word& word) const {
        const auto iter = entries_.find(word);
        return iter == entries_.end() ? ScaledProduct{0.0} : iter->second;
    }

    void exchange_contents(ScaledDual& other) { entries_.swap(other.entries_); }

  private:
    std::pmr::unordered_map<Word, ScaledProduct, PauliWordHash<Word>> entries_;
};

} // namespace pauliprop::gradient_detail
#endif
