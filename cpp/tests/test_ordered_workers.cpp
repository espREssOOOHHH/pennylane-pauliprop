#include <pauliprop/detail/ordered_workers.hpp>
#include <pauliprop/storage/workspace.hpp>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers.hpp>

#include <array>
#include <cstddef>
#include <memory_resource>
#include <stdexcept>
#include <string>

TEST_CASE("Native workers preserve measurement positions and propagate failures in input order",
          "[T32][T33]") {
    constexpr std::array<std::size_t, 4> thread_counts{1, 2, 4, 8};
    for (const auto threads : thread_counts) {
        std::array<std::size_t, 11> output{};
        pauliprop::for_ordered_workers(output.size(), threads,
                                       [&](std::size_t index) { output[index] = index + 1; });
        for (std::size_t index = 0; index < output.size(); ++index) {
            CAPTURE(threads, index);
            CHECK((output[index] == index + 1));
        }

        const auto throws = [&](std::size_t index) {
            if (index == 3 || index == 9) {
                throw std::runtime_error("failed at " + std::to_string(index));
            }
        };
        CHECK_THROWS_WITH(pauliprop::for_ordered_workers(output.size(), threads, throws),
                          "failed at 3");
    }
}

TEST_CASE("Workspace bytes become available after deallocation", "[T33]") {
    constexpr std::size_t limit = 2 * sizeof(int);
    pauliprop::WorkspaceResource resource{limit};
    {
        std::pmr::vector<int> scratch(2, &resource);
        CHECK_THROWS_AS(resource.allocate(1), pauliprop::ResourceLimitError);
        CHECK((resource.peak_bytes() == limit));
    }
    std::pmr::vector<int> scratch(2, &resource);
    CHECK((scratch.size() == 2));
    CHECK((resource.peak_bytes() == limit));
}
