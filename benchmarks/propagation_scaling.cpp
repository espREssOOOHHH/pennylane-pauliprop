#include <pauliprop/propagation/propagator.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <memory_resource>
#include <stdexcept>
#include <string_view>
#include <vector>

using namespace pauliprop;

template <typename Word, typename Sum> void measure(std::string_view backend, std::size_t count) {
    constexpr std::uint32_t wires = 16;
    std::vector<Term<Word>> observable;
    observable.reserve(count);
    for (std::size_t index = 0; index < count; ++index) {
        Word word{wires};
        for (Wire wire = 0; wire < wires; ++wire) {
            if ((index & (std::size_t{1} << wire)) != 0) {
                word.set(wire, Pauli::Z);
            }
        }
        observable.push_back({word, 1.0});
    }
    const BasicCircuit<Word> circuit{
        wires,
        BasisState::zero(wires),
        {CliffordOperation{CliffordGate::H, {0}}},
    };

    constexpr auto phases = std::to_array<std::string_view>(
        {"first_call", "warmup", "warmup", "steady", "steady", "steady", "steady", "steady"});
    constexpr std::size_t steady_start = 3;
    const auto expected = static_cast<Scalar>(count) / 2.0;
    std::array<std::int64_t, phases.size()> samples{};
    for (auto& elapsed : samples) {
        const auto start = std::chrono::steady_clock::now();
        const auto result = propagation_detail::propagate_sum<Sum, Word>(
            circuit, observable, {}, std::pmr::get_default_resource(), 1);
        const auto snapshot = result.first.snapshot_terms();
        const auto expectation = propagation_detail::overlap<Word>(snapshot, circuit.initial_state);
        elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(
                      std::chrono::steady_clock::now() - start)
                      .count();
        if (snapshot.size() != count || expectation != expected) {
            throw std::runtime_error("Hadamard oracle mismatch");
        }
    }
    std::array<std::int64_t, phases.size() - steady_start> steady{};
    std::copy(samples.begin() + steady_start, samples.end(), steady.begin());
    std::ranges::sort(steady);
    const auto median = steady[steady.size() / 2];
    for (auto& duration : steady) {
        duration = std::abs(duration - median);
    }
    std::ranges::sort(steady);
    const auto mad = steady[steady.size() / 2];

    for (std::size_t index = 0; index < samples.size(); ++index) {
        std::cout << backend << ',' << Word::capacity / 64 << ',' << count << ',' << phases[index]
                  << ',' << index << ',' << samples[index] << ',' << count << ',' << count / 2
                  << ',' << median << ',' << mad << '\n';
    }
}

template <typename Word> void measure_backends(std::size_t count) {
    measure<Word, HashPauliSum<Word>>("cpp_hash", count);
    measure<Word, SortedPauliSum<Word>>("cpp_sorted", count);
}

int main() {
    try {
        std::cout << "backend,limbs,input_terms,phase,sample,elapsed_ns,output_terms,expectation,"
                     "steady_median_ns,steady_mad_ns\n";
        for (const std::size_t count : {2000, 4000, 8000, 16000}) {
            measure_backends<PauliWord<1>>(count);
            measure_backends<PropagationWord>(count);
        }
    } catch (const std::exception& error) {
        std::cerr << "benchmark failed: " << error.what() << '\n';
        return 1;
    }
}
