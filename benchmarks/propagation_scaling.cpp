#include <pauliprop/propagation/propagator.hpp>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iostream>
#include <vector>

using namespace pauliprop;

template <typename Sum> void measure(const char* backend, std::size_t count) {
    constexpr std::uint32_t wires = 16;
    std::vector<Term<PropagationWord>> observable;
    observable.reserve(count);
    for (std::size_t index = 0; index < count; ++index) {
        PropagationWord word{wires};
        for (Wire wire = 0; wire < wires; ++wire) {
            if ((index & (std::size_t{1} << wire)) != 0) {
                word.set(wire, Pauli::Z);
            }
        }
        observable.push_back({word, 1.0});
    }
    const Circuit circuit{
        wires,
        BasisState::zero(wires),
        {
            CliffordOperation{
                CliffordGate::H,
                {0},
            },
        },
    };
    const auto start = std::chrono::steady_clock::now();
    const auto result = propagate<Sum>(circuit, observable);
    const auto elapsed =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    std::cout << backend << ',' << count << ',' << elapsed << ',' << result.terms.size() << '\n';
}

int main() {
    try {
        std::cout << "backend,input_terms,elapsed_ms,output_terms\n";
        for (const std::size_t count : {2000, 4000, 8000, 16000}) {
            measure<HashPauliSum<PropagationWord>>("hash", count);
            measure<SortedPauliSum<PropagationWord>>("sorted", count);
        }
    } catch (const std::exception& error) {
        std::cerr << "benchmark failed: " << error.what() << '\n';
        return 1;
    }
}
