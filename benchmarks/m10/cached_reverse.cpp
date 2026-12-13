#include <pauliprop/differentiation/gradient.hpp>

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/resource.h>
#include <vector>

using namespace pauliprop;
using Clock = std::chrono::steady_clock;

int main(int argc, char** argv) {
    if (argc != 4) {
        return EXIT_FAILURE;
    }
    const auto wires = static_cast<std::uint32_t>(std::stoul(argv[1]));
    const auto depth = std::stoul(argv[2]);
    const bool local = std::string_view{argv[3]} == "local";
    using Word = PauliWord<1>;
    BasicCircuit<Word> circuit{wires, BasisState::zero(wires), {}};
    Word observable{wires};
    std::vector<std::size_t> slots;
    for (Wire wire = 0; wire < wires; ++wire) {
        observable.set(wire, Pauli::Z);
    }
    for (std::size_t angle = 0; angle < depth; ++angle) {
        const auto wire = static_cast<Wire>(angle % wires);
        Word generator{wires};
        generator.set(wire, Pauli::Y);
        slots.push_back(circuit.gates.size());
        circuit.gates.push_back(
            BasicPauliRotation<Word>{generator, 0.31 + 0.013 * static_cast<Scalar>(angle % 7)});
        if (local) {
            circuit.gates.push_back(SingleWireChannel{wire, NoiseChannel::PhaseDamping, 0.08});
        }
    }
    const std::array terms{Term<Word>{observable, 1.0}};
    PropagationOptions options;
    if (local) {
        options.min_abs_coeff = 1e-5;
    }
    const auto semantics = local ? GradientSemantics::LocalTruncated : GradientSemantics::Exact;
    constexpr int warmups = 2;
    constexpr int samples = 7;
    for (int sample = -warmups; sample < samples; ++sample) {
        WorkspaceResource memory;
        const auto start = Clock::now();
        try {
            const auto result = gradient_detail::differentiate_in_workspace<Word>(
                circuit, terms, slots, options, GradientOptions{semantics}, &memory);
            const auto elapsed =
                std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
            if (sample < 0) {
                continue;
            }
            auto usage = rusage{};
            if (getrusage(RUSAGE_SELF, &usage) != 0) {
                throw std::runtime_error("getrusage failed");
            }
#if defined(__APPLE__)
            const auto rss = usage.ru_maxrss;
#else
            const auto rss = usage.ru_maxrss * 1024;
#endif
            std::cout << sample << ',' << elapsed << ',' << memory.peak_bytes() << ',' << rss << ','
                      << result.stats.peak_terms << ',' << result.stats.discarded_terms << ','
                      << std::setprecision(17) << result.expectation << ','
                      << result.gradient.front();
#ifdef PAULIPROP_PROFILE_TRACE
            const auto& profile = gradient_detail::trace_profile;
            std::cout << ',' << profile.state_bytes << ',' << profile.vector_bytes << ','
                      << profile.support_peak << ',' << profile.entries << ','
                      << profile.forward_ns;
#endif
            std::cout << '\n';
        } catch (const ResourceLimitError& error) {
            std::cerr << error.what() << '\n';
            return 2;
        }
    }
}
