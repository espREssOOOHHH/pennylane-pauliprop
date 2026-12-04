#include <catch2/catch_test_macros.hpp>

TEST_CASE("The native target uses the C++20 language standard", "[toolchain]") {
    STATIC_REQUIRE(__cplusplus >= 202002L);
}
