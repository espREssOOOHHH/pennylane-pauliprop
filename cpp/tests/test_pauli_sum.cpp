#include <pauliprop/storage/pauli_sum.hpp>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <random>
#include <vector>

namespace {

using Word = pauliprop::PauliWord<1>;

Word word_from_code(std::uint32_t code) {
    Word word{6};
    for (std::uint32_t wire = 0; wire < word.num_wires(); ++wire) {
        word.set(wire, static_cast<pauliprop::Pauli>(code & 3U));
        code >>= 2U;
    }
    return word;
}

template <typename Sum>
void verify_basic_sum_contract() { // NOLINT(readability-function-cognitive-complexity)
    using namespace pauliprop;
    Sum sum;
    const auto word_x = word_from_code(1);
    const auto word_y = word_from_code(2);
    const auto word_z = word_from_code(3);

    REQUIRE(sum.find(word_x) == 0.0);
    REQUIRE(sum.terms().empty());

    sum.add(word_x, 1.25);
    sum.add(word_y, -2.0);
    sum.add(word_x, 0.75);
    sum.add(word_z, 4.0);
    sum.add(word_z, -4.0);
    REQUIRE(sum.find(word_x) == Catch::Approx(2.0));
    REQUIRE(sum.find(word_y) == Catch::Approx(-2.0));
    sum.canonicalize();

    const auto terms = sum.terms();
    REQUIRE(terms.size() == 2);
    REQUIRE(std::is_sorted(terms.begin(), terms.end(),
                           [](const auto& lhs, const auto& rhs) { return lhs.word < rhs.word; }));
    REQUIRE(sum.find(word_x) == Catch::Approx(2.0));
    REQUIRE(sum.find(word_y) == Catch::Approx(-2.0));
    REQUIRE(sum.find(word_z) == 0.0);

    sum.erase_if([](const auto& term) { return term.coeff < 0.0; });
    REQUIRE(sum.terms().size() == 1);
    REQUIRE(sum.find(word_y) == 0.0);

    sum.clear();
    REQUIRE(sum.terms().empty());
    REQUIRE(sum.find(word_x) == 0.0);
}

template <typename Sum> void verify_random_insertion_order() {
    using namespace pauliprop;
    std::vector<std::pair<Word, double>> contributions;
    contributions.reserve(200);
    std::mt19937 generator{0x53554d53}; // NOLINT(bugprone-random-generator-seed)
    std::uniform_int_distribution<std::uint32_t> word_distribution(0, 4095);
    std::uniform_int_distribution<int> coefficient_distribution(-16, 16);
    for (int index = 0; index < 200; ++index) {
        contributions.emplace_back(word_from_code(word_distribution(generator)),
                                   coefficient_distribution(generator) / 4.0);
    }

    auto forward = contributions;
    auto shuffled = contributions;
    std::shuffle(shuffled.begin(), shuffled.end(), generator);
    Sum lhs;
    Sum rhs;
    for (const auto& [word, coeff] : forward) {
        lhs.add(word, coeff);
    }
    for (const auto& [word, coeff] : shuffled) {
        rhs.add(word, coeff);
    }
    lhs.canonicalize();
    rhs.canonicalize();

    const auto lhs_terms = lhs.terms();
    const auto rhs_terms = rhs.terms();
    REQUIRE(lhs_terms.size() == rhs_terms.size());
    for (std::size_t index = 0; index < lhs_terms.size(); ++index) {
        REQUIRE(lhs_terms[index].word == rhs_terms[index].word);
        REQUIRE(lhs_terms[index].coeff == Catch::Approx(rhs_terms[index].coeff).margin(1e-12));
    }
}

} // namespace

TEST_CASE("Hash and sorted-vector sums merge, find, cancel, sort, and clear terms") {
    verify_basic_sum_contract<pauliprop::HashPauliSum<Word>>();
    verify_basic_sum_contract<pauliprop::SortedPauliSum<Word>>();
}

TEST_CASE("Hash and sorted-vector sums agree across insertion orders") {
    verify_random_insertion_order<pauliprop::HashPauliSum<Word>>();
    verify_random_insertion_order<pauliprop::SortedPauliSum<Word>>();
}
