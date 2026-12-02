#ifndef PENNYLANE_PAULIPROP_ALGEBRA_PAULI_WORD_HPP
#define PENNYLANE_PAULIPROP_ALGEBRA_PAULI_WORD_HPP

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace pauliprop {

using Wire = std::uint32_t;
using Scalar = double;

enum class Pauli : std::uint8_t { I = 0, X = 1, Y = 2, Z = 3 };
enum class Phase : std::uint8_t { Plus = 0, PlusI = 1, Minus = 2, MinusI = 3 };

// A word encodes P(x,z) = i^popcount(x & z) X^x Z^z; wire 0 uses limb 0, bit 0.
template <std::size_t Limbs> class PauliWord {
    static_assert(Limbs == 1 || Limbs == 2 || Limbs == 4 || Limbs == 8,
                  "PauliWord supports 1, 2, 4, or 8 limbs");

  public:
    static constexpr std::size_t limb_count = Limbs;
    static constexpr std::uint32_t capacity = static_cast<std::uint32_t>(Limbs * 64);
    using Mask = std::array<std::uint64_t, Limbs>;

    explicit PauliWord(std::uint32_t num_wires) : num_wires_{num_wires} {
        if (num_wires == 0 || num_wires > capacity) {
            throw std::invalid_argument("PauliWord wire count must fit its limb capacity");
        }
    }

    [[nodiscard]] static PauliWord from_masks(std::uint32_t num_wires, const Mask& x_mask,
                                              const Mask& z_mask) {
        PauliWord word{num_wires};
        if (!has_only_valid_bits(num_wires, x_mask) || !has_only_valid_bits(num_wires, z_mask)) {
            throw std::invalid_argument("PauliWord masks set bits outside the declared wires");
        }
        word.x_ = x_mask;
        word.z_ = z_mask;
        return word;
    }

    [[nodiscard]] static PauliWord from_string(std::string_view value) {
        if (value.size() > capacity) {
            throw std::invalid_argument("Pauli string exceeds the word's wire capacity");
        }
        PauliWord word{static_cast<std::uint32_t>(value.size())};
        for (std::uint32_t wire = 0; wire < word.num_wires_; ++wire) {
            word.set(wire, pauli_from_char(value[wire]));
        }
        return word;
    }

    [[nodiscard]] std::uint32_t num_wires() const noexcept { return num_wires_; }

    [[nodiscard]] Pauli at(Wire wire) const {
        check_wire(wire);
        const auto limb = wire / 64;
        const auto bit = std::uint64_t{1} << (wire % 64);
        const bool x_bit = (x_[limb] & bit) != 0;
        const bool z_bit = (z_[limb] & bit) != 0;
        if (x_bit && z_bit) {
            return Pauli::Y;
        }
        if (x_bit) {
            return Pauli::X;
        }
        if (z_bit) {
            return Pauli::Z;
        }
        return Pauli::I;
    }

    void set(Wire wire, Pauli pauli) {
        check_wire(wire);
        switch (pauli) {
        case Pauli::I:
        case Pauli::X:
        case Pauli::Y:
        case Pauli::Z:
            break;
        default:
            throw std::invalid_argument("Invalid Pauli value");
        }
        const auto limb = wire / 64;
        const auto bit = std::uint64_t{1} << (wire % 64);
        x_[limb] &= ~bit;
        z_[limb] &= ~bit;
        switch (pauli) {
        case Pauli::I:
            break;
        case Pauli::X:
            x_[limb] |= bit;
            break;
        case Pauli::Y:
            x_[limb] |= bit;
            z_[limb] |= bit;
            break;
        case Pauli::Z:
            z_[limb] |= bit;
            break;
        }
    }

    [[nodiscard]] std::uint32_t weight() const noexcept {
        std::uint32_t result = 0;
        for (std::size_t limb = 0; limb < Limbs; ++limb) {
            result += static_cast<std::uint32_t>(std::popcount(x_[limb] | z_[limb]));
        }
        return result;
    }

    [[nodiscard]] const Mask& x_masks() const noexcept { return x_; }
    [[nodiscard]] const Mask& z_masks() const noexcept { return z_; }

    // String position i denotes internal wire i (the least-significant encoded wire first).
    [[nodiscard]] std::string to_string() const {
        std::string result;
        result.reserve(num_wires_);
        for (Wire wire = 0; wire < num_wires_; ++wire) {
            result.push_back(char_for_pauli(at(wire)));
        }
        return result;
    }

    [[nodiscard]] bool operator==(const PauliWord&) const = default;

    [[nodiscard]] bool operator<(const PauliWord& other) const noexcept {
        if (num_wires_ != other.num_wires_) {
            return num_wires_ < other.num_wires_;
        }
        if (x_ != other.x_) {
            return x_ < other.x_;
        }
        return z_ < other.z_;
    }

  private:
    std::uint32_t num_wires_;
    Mask x_{};
    Mask z_{};

    void check_wire(Wire wire) const {
        if (wire >= num_wires_) {
            throw std::out_of_range("PauliWord wire index is out of range");
        }
    }

    [[nodiscard]] static bool has_only_valid_bits(std::uint32_t num_wires, const Mask& mask) {
        const auto used_limbs = (num_wires + 63) / 64;
        for (std::size_t limb = used_limbs; limb < Limbs; ++limb) {
            if (mask[limb] != 0) {
                return false;
            }
        }
        const auto remainder = num_wires % 64;
        if (remainder == 0) {
            return true;
        }
        const auto valid_mask = (std::uint64_t{1} << remainder) - 1;
        return (mask[(num_wires - 1) / 64] & ~valid_mask) == 0;
    }

    [[nodiscard]] static Pauli pauli_from_char(char value) {
        switch (value) {
        case 'I':
            return Pauli::I;
        case 'X':
            return Pauli::X;
        case 'Y':
            return Pauli::Y;
        case 'Z':
            return Pauli::Z;
        default:
            throw std::invalid_argument("Pauli strings may contain only I, X, Y, and Z");
        }
    }

    [[nodiscard]] static char char_for_pauli(Pauli pauli) noexcept {
        constexpr std::array chars{'I', 'X', 'Y', 'Z'};
        return chars[static_cast<std::size_t>(pauli)];
    }
};

template <typename Word> struct Product {
    Word word;
    Phase phase;
};

template <std::size_t Limbs>
[[nodiscard]] Product<PauliWord<Limbs>> multiply(const PauliWord<Limbs>& lhs,
                                                 const PauliWord<Limbs>& rhs) {
    if (lhs.num_wires() != rhs.num_wires()) {
        throw std::invalid_argument("Cannot multiply Pauli words with different wire counts");
    }

    typename PauliWord<Limbs>::Mask product_x{};
    typename PauliWord<Limbs>::Mask product_z{};
    // The product phase is k(lhs) + k(rhs) - k(lhs xor rhs) + 2 popcount(z_lhs & x_rhs), mod 4.
    int exponent = 0;
    for (std::size_t limb = 0; limb < Limbs; ++limb) {
        const auto lhs_x = lhs.x_masks()[limb];
        const auto lhs_z = lhs.z_masks()[limb];
        const auto rhs_x = rhs.x_masks()[limb];
        const auto rhs_z = rhs.z_masks()[limb];
        product_x[limb] = lhs_x ^ rhs_x;
        product_z[limb] = lhs_z ^ rhs_z;
        exponent += static_cast<int>(std::popcount(lhs_x & lhs_z));
        exponent += static_cast<int>(std::popcount(rhs_x & rhs_z));
        exponent -= static_cast<int>(std::popcount(product_x[limb] & product_z[limb]));
        exponent += 2 * static_cast<int>(std::popcount(lhs_z & rhs_x));
    }
    exponent = ((exponent % 4) + 4) % 4;
    return {
        PauliWord<Limbs>::from_masks(lhs.num_wires(), product_x, product_z),
        static_cast<Phase>(exponent),
    };
}

template <std::size_t Limbs>
[[nodiscard]] bool commutes(const PauliWord<Limbs>& lhs, const PauliWord<Limbs>& rhs) {
    if (lhs.num_wires() != rhs.num_wires()) {
        throw std::invalid_argument("Cannot compare Pauli words with different wire counts");
    }
    unsigned parity = 0;
    for (std::size_t limb = 0; limb < Limbs; ++limb) {
        parity += std::popcount(lhs.x_masks()[limb] & rhs.z_masks()[limb]);
        parity += std::popcount(lhs.z_masks()[limb] & rhs.x_masks()[limb]);
    }
    return parity % 2 == 0;
}

template <typename Label> class WireMap {
  public:
    explicit WireMap(std::vector<Label> labels) : labels_{std::move(labels)} {
        indices_.reserve(labels_.size());
        for (std::size_t index = 0; index < labels_.size(); ++index) {
            const auto [unused, inserted] =
                indices_.emplace(labels_[index], static_cast<Wire>(index));
            (void)unused;
            if (!inserted) {
                throw std::invalid_argument("Wire labels must be unique");
            }
        }
    }

    [[nodiscard]] std::size_t size() const noexcept { return labels_.size(); }

    [[nodiscard]] Wire index_of(const Label& label) const {
        const auto iterator = indices_.find(label);
        if (iterator == indices_.end()) {
            throw std::out_of_range("Unknown wire label");
        }
        return iterator->second;
    }

    [[nodiscard]] const Label& label_at(Wire wire) const {
        if (wire >= labels_.size()) {
            throw std::out_of_range("Wire index is out of range");
        }
        return labels_[wire];
    }

  private:
    std::vector<Label> labels_;
    std::unordered_map<Label, Wire> indices_;
};

template <typename Word> struct PauliWordHash {
    [[nodiscard]] std::size_t operator()(const Word& word) const noexcept {
        std::size_t seed = word.num_wires();
        for (std::size_t limb = 0; limb < Word::limb_count; ++limb) {
            combine(seed, std::hash<std::uint64_t>{}(word.x_masks()[limb]));
            combine(seed, std::hash<std::uint64_t>{}(word.z_masks()[limb]));
        }
        return seed;
    }

  private:
    static void combine(std::size_t& seed, std::size_t value) noexcept {
        seed ^= value + std::size_t{0x9e3779b9} + (seed << 6U) + (seed >> 2U);
    }
};

} // namespace pauliprop

#endif // PENNYLANE_PAULIPROP_ALGEBRA_PAULI_WORD_HPP
