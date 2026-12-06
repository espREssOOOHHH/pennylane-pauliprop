#ifndef PENNYLANE_PAULIPROP_KERNELS_CLIFFORD_HPP
#define PENNYLANE_PAULIPROP_KERNELS_CLIFFORD_HPP

#include <pauliprop/algebra/pauli_word.hpp>

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>

namespace pauliprop {

enum class CliffordGate : std::uint8_t { X, Y, Z, H, S, SAdjoint, CNOT, CY, CZ, SWAP };

namespace detail {

template <std::size_t Limbs>
[[nodiscard]] PauliWord<Limbs> clifford_word(std::uint32_t num_wires, Wire first, Pauli first_pauli,
                                             Wire second = 0, Pauli second_pauli = Pauli::I) {
    PauliWord<Limbs> result{num_wires};
    result.set(first, first_pauli);
    if (second_pauli != Pauli::I) {
        result.set(second, second_pauli);
    }
    return result;
}

[[nodiscard]] inline Phase add_phase(Phase lhs, Phase rhs) noexcept {
    return static_cast<Phase>((static_cast<unsigned>(lhs) + static_cast<unsigned>(rhs)) % 4U);
}

template <std::size_t Limbs>
[[nodiscard]] Product<PauliWord<Limbs>> compose_products(const Product<PauliWord<Limbs>>& lhs,
                                                         const Product<PauliWord<Limbs>>& rhs) {
    const auto product = multiply(lhs.word, rhs.word);
    return {product.word, add_phase(add_phase(lhs.phase, rhs.phase), product.phase)};
}

[[nodiscard]] inline bool is_one_wire_gate(CliffordGate gate) noexcept {
    switch (gate) {
    case CliffordGate::X:
    case CliffordGate::Y:
    case CliffordGate::Z:
    case CliffordGate::H:
    case CliffordGate::S:
    case CliffordGate::SAdjoint:
        return true;
    case CliffordGate::CNOT:
    case CliffordGate::CY:
    case CliffordGate::CZ:
    case CliffordGate::SWAP:
        return false;
    }
    return false;
}

[[nodiscard]] inline bool is_valid_gate(CliffordGate gate) noexcept {
    switch (gate) {
    case CliffordGate::X:
    case CliffordGate::Y:
    case CliffordGate::Z:
    case CliffordGate::H:
    case CliffordGate::S:
    case CliffordGate::SAdjoint:
    case CliffordGate::CNOT:
    case CliffordGate::CY:
    case CliffordGate::CZ:
    case CliffordGate::SWAP:
        return true;
    }
    return false;
}

template <std::size_t Limbs>
[[nodiscard]] Product<PauliWord<Limbs>> one_wire_x_image(std::uint32_t num_wires, CliffordGate gate,
                                                         Wire wire) {
    const auto single = [&](Pauli pauli) { return clifford_word<Limbs>(num_wires, wire, pauli); };
    switch (gate) {
    case CliffordGate::X:
        return {single(Pauli::X), Phase::Plus};
    case CliffordGate::Y:
    case CliffordGate::Z:
        return {single(Pauli::X), Phase::Minus};
    case CliffordGate::H:
        return {single(Pauli::Z), Phase::Plus};
    case CliffordGate::S:
        return {single(Pauli::Y), Phase::Minus};
    case CliffordGate::SAdjoint:
        return {single(Pauli::Y), Phase::Plus};
    case CliffordGate::CNOT:
    case CliffordGate::CY:
    case CliffordGate::CZ:
    case CliffordGate::SWAP:
        break;
    }
    return {single(Pauli::X), Phase::Plus};
}

template <std::size_t Limbs>
[[nodiscard]] Product<PauliWord<Limbs>> two_wire_x_image(std::uint32_t num_wires, CliffordGate gate,
                                                         Wire control, Wire target, Wire wire) {
    const auto single = [&](Pauli pauli) { return clifford_word<Limbs>(num_wires, wire, pauli); };
    const auto pair = [&](Pauli control_pauli, Pauli target_pauli) {
        return clifford_word<Limbs>(num_wires, control, control_pauli, target, target_pauli);
    };
    if (gate == CliffordGate::SWAP) {
        if (wire == control) {
            return {clifford_word<Limbs>(num_wires, target, Pauli::X), Phase::Plus};
        }
        if (wire == target) {
            return {clifford_word<Limbs>(num_wires, control, Pauli::X), Phase::Plus};
        }
        return {single(Pauli::X), Phase::Plus};
    }
    switch (gate) {
    case CliffordGate::CNOT:
        if (wire == control) {
            return {pair(Pauli::X, Pauli::X), Phase::Plus};
        }
        break;
    case CliffordGate::CY:
        if (wire == control) {
            return {pair(Pauli::X, Pauli::Y), Phase::Plus};
        }
        if (wire == target) {
            return {pair(Pauli::Z, Pauli::X), Phase::Plus};
        }
        break;
    case CliffordGate::CZ:
        if (wire == control) {
            return {pair(Pauli::X, Pauli::Z), Phase::Plus};
        }
        if (wire == target) {
            return {pair(Pauli::Z, Pauli::X), Phase::Plus};
        }
        break;
    case CliffordGate::X:
    case CliffordGate::Y:
    case CliffordGate::Z:
    case CliffordGate::H:
    case CliffordGate::S:
    case CliffordGate::SAdjoint:
    case CliffordGate::SWAP:
        break;
    }
    return {single(Pauli::X), Phase::Plus};
}

template <std::size_t Limbs>
[[nodiscard]] Product<PauliWord<Limbs>> x_generator_image(std::uint32_t num_wires,
                                                          CliffordGate gate,
                                                          std::span<const Wire> wires, Wire wire) {
    if (wires.size() == 1) {
        return wire == wires[0] ? one_wire_x_image<Limbs>(num_wires, gate, wire)
                                : Product<PauliWord<Limbs>>{
                                      clifford_word<Limbs>(num_wires, wire, Pauli::X),
                                      Phase::Plus,
                                  };
    }
    return two_wire_x_image<Limbs>(num_wires, gate, wires[0], wires[1], wire);
}

template <std::size_t Limbs>
[[nodiscard]] Product<PauliWord<Limbs>> one_wire_z_image(std::uint32_t num_wires, CliffordGate gate,
                                                         Wire wire) {
    const auto single = [&](Pauli pauli) { return clifford_word<Limbs>(num_wires, wire, pauli); };
    switch (gate) {
    case CliffordGate::X:
    case CliffordGate::Y:
        return {single(Pauli::Z), Phase::Minus};
    case CliffordGate::Z:
    case CliffordGate::S:
    case CliffordGate::SAdjoint:
        return {single(Pauli::Z), Phase::Plus};
    case CliffordGate::H:
        return {single(Pauli::X), Phase::Plus};
    case CliffordGate::CNOT:
    case CliffordGate::CY:
    case CliffordGate::CZ:
    case CliffordGate::SWAP:
        break;
    }
    return {single(Pauli::Z), Phase::Plus};
}

template <std::size_t Limbs>
[[nodiscard]] Product<PauliWord<Limbs>> two_wire_z_image(std::uint32_t num_wires, CliffordGate gate,
                                                         Wire control, Wire target, Wire wire) {
    const auto single = [&](Pauli pauli) { return clifford_word<Limbs>(num_wires, wire, pauli); };
    const auto pair = [&](Pauli control_pauli, Pauli target_pauli) {
        return clifford_word<Limbs>(num_wires, control, control_pauli, target, target_pauli);
    };
    if (gate == CliffordGate::SWAP) {
        if (wire == control) {
            return {clifford_word<Limbs>(num_wires, target, Pauli::Z), Phase::Plus};
        }
        if (wire == target) {
            return {clifford_word<Limbs>(num_wires, control, Pauli::Z), Phase::Plus};
        }
        return {single(Pauli::Z), Phase::Plus};
    }
    if (wire == target && (gate == CliffordGate::CNOT || gate == CliffordGate::CY)) {
        return {pair(Pauli::Z, Pauli::Z), Phase::Plus};
    }
    return {single(Pauli::Z), Phase::Plus};
}

template <std::size_t Limbs>
[[nodiscard]] Product<PauliWord<Limbs>> z_generator_image(std::uint32_t num_wires,
                                                          CliffordGate gate,
                                                          std::span<const Wire> wires, Wire wire) {
    if (wires.size() == 1) {
        return wire == wires[0] ? one_wire_z_image<Limbs>(num_wires, gate, wire)
                                : Product<PauliWord<Limbs>>{
                                      clifford_word<Limbs>(num_wires, wire, Pauli::Z),
                                      Phase::Plus,
                                  };
    }
    return two_wire_z_image<Limbs>(num_wires, gate, wires[0], wires[1], wire);
}

// Build local tables from the generator-image reference. Every entry is a
// signed tensor product on the operated wires only.
inline Product<PauliWord<1>> local_clifford_reference(const PauliWord<1>& word, CliffordGate gate,
                                                      std::span<const Wire> wires) {
    unsigned y_count = 0;
    for (std::size_t limb = 0; limb < 1; ++limb) {
        y_count += std::popcount(word.x_masks()[limb] & word.z_masks()[limb]);
    }
    Product<PauliWord<1>> result{
        PauliWord<1>{word.num_wires()},
        static_cast<Phase>(y_count % 4U),
    };
    for (std::size_t limb = 0; limb < 1; ++limb) {
        auto set_bits = word.x_masks()[limb];
        while (set_bits != 0) {
            const auto wire = static_cast<Wire>((limb * 64) + std::countr_zero(set_bits));
            result = detail::compose_products(
                result, detail::x_generator_image<1>(word.num_wires(), gate, wires, wire));
            set_bits &= set_bits - 1;
        }
    }
    for (std::size_t limb = 0; limb < 1; ++limb) {
        auto set_bits = word.z_masks()[limb];
        while (set_bits != 0) {
            const auto wire = static_cast<Wire>((limb * 64) + std::countr_zero(set_bits));
            result = detail::compose_products(
                result, detail::z_generator_image<1>(word.num_wires(), gate, wires, wire));
            set_bits &= set_bits - 1;
        }
    }
    return result;
}

struct CliffordImage {
    Pauli first;
    Pauli second;
    Phase phase;
};

inline std::size_t local_index(Pauli first, Pauli second) {
    return (static_cast<std::size_t>(first) * 4) + static_cast<std::size_t>(second);
}

inline CliffordImage local_clifford_image(CliffordGate gate, Pauli first, Pauli second) {
    static const auto table = [] {
        constexpr std::array<Wire, 2> local_wires{0, 1};
        std::array<std::array<CliffordImage, 16>, 10> images{};
        for (std::size_t gate_index = 0; gate_index < images.size(); ++gate_index) {
            const auto local_gate = static_cast<CliffordGate>(gate_index);
            const auto width = is_one_wire_gate(local_gate) ? 1U : 2U;
            const auto active_wires = std::span<const Wire>{local_wires}.first(width);
            for (std::size_t entry = 0; entry < images[gate_index].size(); ++entry) {
                PauliWord<1> local{width};
                local.set(0, static_cast<Pauli>(entry / 4));
                if (width == 2) {
                    local.set(1, static_cast<Pauli>(entry % 4));
                }
                const auto mapped = local_clifford_reference(local, local_gate, active_wires);
                images[gate_index][entry] = {
                    mapped.word.at(0),
                    width == 2 ? mapped.word.at(1) : Pauli::I,
                    mapped.phase,
                };
            }
        }
        return images;
    }();
    return table[static_cast<std::size_t>(gate)][local_index(first, second)];
}

} // namespace detail

template <std::size_t Limbs>
[[nodiscard]] Product<PauliWord<Limbs>>
apply_clifford(const PauliWord<Limbs>& word, CliffordGate gate, std::span<const Wire> wires) {
    if (!detail::is_valid_gate(gate)) {
        throw std::invalid_argument("Invalid Clifford gate");
    }
    const bool one_wire = detail::is_one_wire_gate(gate);
    if ((one_wire && wires.size() != 1) || (!one_wire && wires.size() != 2)) {
        throw std::invalid_argument("Clifford gate received the wrong number of wires");
    }
    for (const auto wire : wires) {
        if (wire >= word.num_wires()) {
            throw std::out_of_range("Clifford wire index is out of range");
        }
    }
    if (wires.size() == 2 && wires[0] == wires[1]) {
        throw std::invalid_argument("Two-wire Clifford gates require distinct wires");
    }

    const auto first = word.at(wires[0]);
    const auto second = one_wire ? Pauli::I : word.at(wires[1]);
    const auto image = detail::local_clifford_image(gate, first, second);
    auto output = word;
    output.set(wires[0], image.first);
    if (!one_wire) {
        output.set(wires[1], image.second);
    }
    return {output, image.phase};
}

[[nodiscard]] inline CliffordGate inverse_clifford(CliffordGate gate) {
    switch (gate) {
    case CliffordGate::S:
        return CliffordGate::SAdjoint;
    case CliffordGate::SAdjoint:
        return CliffordGate::S;
    case CliffordGate::X:
    case CliffordGate::Y:
    case CliffordGate::Z:
    case CliffordGate::H:
    case CliffordGate::CNOT:
    case CliffordGate::CY:
    case CliffordGate::CZ:
    case CliffordGate::SWAP:
        return gate;
    }
    throw std::invalid_argument("Invalid Clifford gate");
}

} // namespace pauliprop

#endif // PENNYLANE_PAULIPROP_KERNELS_CLIFFORD_HPP
