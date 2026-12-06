#include <pauliprop/storage/pauli_sum.hpp>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

// Parenthesized REQUIRE expressions avoid LLVM 18 false positives from
// Catch2 3.4 comparison decomposition (bugprone-chained-comparison).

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

    REQUIRE((sum.find(word_x) == 0.0));
    REQUIRE((sum.snapshot_terms().empty()));

    sum.add(word_x, 1.25);
    sum.add(word_y, -2.0);
    sum.add(word_x, 0.75);
    sum.add(word_z, 4.0);
    sum.add(word_z, -4.0);
    REQUIRE((sum.find(word_x) == Catch::Approx(2.0)));
    REQUIRE((sum.find(word_y) == Catch::Approx(-2.0)));
    sum.canonicalize();

    const auto terms = sum.snapshot_terms();
    REQUIRE((terms.size() == 2));
    REQUIRE((std::is_sorted(terms.begin(), terms.end(),
                            [](const auto& lhs, const auto& rhs) { return lhs.word < rhs.word; })));
    REQUIRE((sum.find(word_x) == Catch::Approx(2.0)));
    REQUIRE((sum.find(word_y) == Catch::Approx(-2.0)));
    REQUIRE((sum.find(word_z) == 0.0));

    sum.erase_if([](const auto& term) { return term.coeff < 0.0; });
    REQUIRE((sum.snapshot_terms().size() == 1));
    REQUIRE((sum.find(word_y) == 0.0));

    sum.clear();
    REQUIRE((sum.snapshot_terms().empty()));
    REQUIRE((sum.find(word_x) == 0.0));
}

template <typename Sum> void verify_random_insertion_order() {
    using namespace pauliprop;
    std::vector<std::pair<Word, double>> contributions;
    contributions.reserve(200);
    constexpr std::uint32_t seed = 0x53554d53;
    CAPTURE(seed);
    std::mt19937 generator{seed}; // NOLINT(bugprone-random-generator-seed)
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

    const auto lhs_terms = lhs.snapshot_terms();
    const auto rhs_terms = rhs.snapshot_terms();
    REQUIRE((lhs_terms.size() == rhs_terms.size()));
    for (std::size_t index = 0; index < lhs_terms.size(); ++index) {
        REQUIRE((lhs_terms[index].word == rhs_terms[index].word));
        REQUIRE((lhs_terms[index].coeff == Catch::Approx(rhs_terms[index].coeff).margin(1e-12)));
    }
}

} // namespace

namespace {

template <typename Sum> void verify_merge_before_filter() {
    Sum sum;
    const auto retained = word_from_code(1);
    const auto cancelled = word_from_code(2);
    sum.add(retained, 0.006);
    sum.add(retained, 0.006);
    sum.add(cancelled, 0.02);
    sum.add(cancelled, -0.02);
    std::size_t visits = 0;
    sum.erase_if([&visits](const auto& term) {
        ++visits;
        return std::abs(term.coeff) < 0.01;
    });
    REQUIRE((visits == 1));
    REQUIRE((sum.find(retained) == Catch::Approx(0.012)));
    REQUIRE((sum.find(cancelled) == 0.0));
}

template <typename Sum> void verify_logical_size() {
    Sum sum;
    sum.add(word_from_code(1), 0.3);
    sum.add(word_from_code(1), 0.2);
    sum.add(word_from_code(2), 1.0);
    sum.add(word_from_code(2), -1.0);
    sum.add(word_from_code(3), 0.0);
    REQUIRE((sum.size() == 1));
    REQUIRE((sum.size() == sum.snapshot_terms().size()));
    REQUIRE((sum.storage_size() >= sum.size()));
    sum.canonicalize();
    REQUIRE((sum.size() == 1));
    REQUIRE((sum.storage_size() == 1));
}

// Catch2 assertion macro expansion inflates the reported control-flow complexity.
template <typename Sum>
void verify_wire_dimension() { // NOLINT(readability-function-cognitive-complexity)
    Sum sum;
    const Word first{6};
    const Word incompatible{5};
    sum.add(first, 0.0);
    REQUIRE((sum.num_wires() == 6));
    sum.canonicalize();
    REQUIRE_THROWS_AS(sum.add(incompatible, 1.0), std::invalid_argument);
    REQUIRE_THROWS_AS(sum.find(incompatible), std::invalid_argument);
    REQUIRE((sum.find(first) == 0.0));
    sum.clear();
    REQUIRE_FALSE(sum.num_wires().has_value());
    REQUIRE_NOTHROW(sum.add(incompatible, 1.0));
    REQUIRE((sum.find(incompatible) == 1.0));
}

// Catch2 exception assertions expand into nested try/catch blocks.
template <typename Sum>
void verify_finite_coefficients() { // NOLINT(readability-function-cognitive-complexity)
    Sum sum;
    const auto word = word_from_code(1);
    const auto other = word_from_code(2);
    sum.add(word, std::numeric_limits<double>::max());
    for (const double invalid : {
             std::numeric_limits<double>::quiet_NaN(),
             std::numeric_limits<double>::infinity(),
             -std::numeric_limits<double>::infinity(),
         }) {
        REQUIRE_THROWS_AS(sum.add(other, invalid), std::invalid_argument);
    }
    REQUIRE_THROWS_AS(sum.add(word, std::numeric_limits<double>::max()), std::overflow_error);
    REQUIRE((sum.find(word) == std::numeric_limits<double>::max()));
    REQUIRE((sum.find(other) == 0.0));
    sum.canonicalize();
    REQUIRE((sum.size() == 1));

    sum.clear();
    sum.add(word, -std::numeric_limits<double>::max());
    REQUIRE_THROWS_AS(sum.add(word, -std::numeric_limits<double>::max()), std::overflow_error);
    REQUIRE((sum.find(word) == -std::numeric_limits<double>::max()));

    Sum empty;
    REQUIRE_THROWS_AS(empty.add(Word{5}, std::numeric_limits<double>::infinity()),
                      std::invalid_argument);
    REQUIRE_NOTHROW(empty.add(Word{6}, -1.0));
}

// Catch2 assertion macro expansion inflates the reported control-flow complexity.
template <typename Sum>
void verify_traversal() { // NOLINT(readability-function-cognitive-complexity)
    Sum sum;
    const auto word = word_from_code(1);
    const auto cancelled = word_from_code(2);
    sum.add(word, 0.25);
    sum.add(word, 0.75);
    sum.add(cancelled, 0.0);
    const auto snapshot = sum.snapshot_terms();
    for (const bool canonical : {false, true}) {
        if (canonical) {
            sum.canonicalize();
        }
        std::size_t visited = 0;
        sum.for_each_term([&](const auto& key, double coeff) {
            ++visited;
            REQUIRE((key == word));
            REQUIRE((coeff == 1.0));
        });
        REQUIRE((visited == 1));
    }
    sum.clear();
    REQUIRE((snapshot.size() == 1));
    REQUIRE((snapshot.front().word == word));
    REQUIRE((snapshot.front().coeff == 1.0));
}

template <std::size_t Limbs> pauliprop::PauliWord<Limbs> wide_word_from_code(std::uint32_t code) {
    using WideWord = pauliprop::PauliWord<Limbs>;
    WideWord result{WideWord::capacity};
    for (std::uint32_t wire = 0; wire < 6; ++wire) {
        result.set(wire, static_cast<pauliprop::Pauli>((code >> (wire * 2)) & 3U));
    }
    result.set(WideWord::capacity - 1, static_cast<pauliprop::Pauli>(code & 3U));
    return result;
}

template <typename WordType>
void compare_backends(const std::vector<std::pair<WordType, double>>& contributions) {
    pauliprop::HashPauliSum<WordType> hash;
    pauliprop::SortedPauliSum<WordType> sorted;
    for (const auto& [word, coeff] : contributions) {
        hash.add(word, coeff);
        sorted.add(word, coeff);
    }
    REQUIRE((hash.size() == sorted.size()));
    hash.canonicalize();
    sorted.canonicalize();
    const auto hash_terms = hash.snapshot_terms();
    const auto sorted_terms = sorted.snapshot_terms();
    REQUIRE((hash_terms.size() == sorted_terms.size()));
    for (std::size_t index = 0; index < hash_terms.size(); ++index) {
        CAPTURE(index, hash_terms[index].word.to_string());
        REQUIRE((hash_terms[index].word == sorted_terms[index].word));
        REQUIRE((hash_terms[index].coeff == sorted_terms[index].coeff));
    }
}

template <std::size_t Limbs> void verify_cross_backend_differential() {
    using WideWord = pauliprop::PauliWord<Limbs>;
    constexpr std::uint32_t seed = 0x44494646;
    CAPTURE(seed, Limbs);
    std::mt19937 generator{seed}; // NOLINT(bugprone-random-generator-seed)
    std::uniform_int_distribution<std::uint32_t> word_distribution(0, 7);
    std::uniform_int_distribution<int> coefficient_distribution(-16, 16);
    std::vector<std::pair<WideWord, double>> contributions;
    contributions.reserve(1003);
    for (int index = 0; index < 1000; ++index) {
        contributions.emplace_back(wide_word_from_code<Limbs>(word_distribution(generator)),
                                   coefficient_distribution(generator) / 4.0);
    }
    contributions.emplace_back(wide_word_from_code<Limbs>(8), 2.0);
    contributions.emplace_back(wide_word_from_code<Limbs>(8), -2.0);
    contributions.emplace_back(wide_word_from_code<Limbs>(9), 0.0);
    compare_backends(contributions);
    std::shuffle(contributions.begin(), contributions.end(), generator);
    compare_backends(contributions);
}

struct CompensatedReference {
    void add(double coeff) {
        const auto value = static_cast<long double>(coeff);
        const auto next = sum + value;
        correction +=
            std::abs(sum) >= std::abs(value) ? (sum - next) + value : (value - next) + sum;
        sum = next;
    }

    [[nodiscard]] long double value() const { return sum + correction; }

    // Compensation also helps platforms where long double has FP64 precision.
    long double sum = 0.0L;
    long double correction = 0.0L;
};

template <typename Sum> void verify_decimal_reference() {
    Sum sum;
    std::map<Word, CompensatedReference> reference;
    // A fixed contribution order is part of this numerical fixture. Arbitrary
    // permutations of non-exact decimal FP64 values need not produce equal bits.
    for (std::uint32_t index = 0; index < 256; ++index) {
        const auto word = word_from_code(index % 4);
        for (const double coeff : {1.0, 1e-13, -1.0, 0.1, 0.2, -0.3}) {
            sum.add(word, coeff);
            reference[word].add(coeff);
        }
    }
    sum.canonicalize();
    for (const auto& [word, reference_sum] : reference) {
        const auto expected = reference_sum.value();
        CAPTURE(word.to_string(), expected);
        REQUIRE((std::abs(static_cast<long double>(sum.find(word)) - expected) <= 1e-12L));
    }
}

} // namespace

TEST_CASE("PauliSum filters merged nonzero coefficients", "[T05]") {
    verify_merge_before_filter<pauliprop::HashPauliSum<Word>>();
    verify_merge_before_filter<pauliprop::SortedPauliSum<Word>>();
}

TEST_CASE("PauliSum size counts logical nonzero terms before canonicalization", "[T05]") {
    verify_logical_size<pauliprop::HashPauliSum<Word>>();
    verify_logical_size<pauliprop::SortedPauliSum<Word>>();
}

TEST_CASE("PauliSum preserves one wire dimension until clear", "[T05]") {
    verify_wire_dimension<pauliprop::HashPauliSum<Word>>();
    verify_wire_dimension<pauliprop::SortedPauliSum<Word>>();
}

TEST_CASE("PauliSum rejects nonfinite inputs and overflow without mutation", "[T05]") {
    verify_finite_coefficients<pauliprop::HashPauliSum<Word>>();
    verify_finite_coefficients<pauliprop::SortedPauliSum<Word>>();
}

TEST_CASE("PauliSum traversal and owning snapshots expose canonical terms", "[T05]") {
    verify_traversal<pauliprop::HashPauliSum<Word>>();
    verify_traversal<pauliprop::SortedPauliSum<Word>>();
}

TEST_CASE("Hash and sorted-vector sums match on shared collision-heavy workloads", "[T06]") {
    verify_cross_backend_differential<1>();
    verify_cross_backend_differential<2>();
    verify_cross_backend_differential<4>();
    verify_cross_backend_differential<8>();
}

TEST_CASE("Fixed-order decimal accumulation agrees with a compensated reference", "[T06]") {
    verify_decimal_reference<pauliprop::HashPauliSum<Word>>();
    verify_decimal_reference<pauliprop::SortedPauliSum<Word>>();
}

TEST_CASE("Hash and sorted-vector sums merge, find, cancel, sort, and clear terms", "[T05]") {
    verify_basic_sum_contract<pauliprop::HashPauliSum<Word>>();
    verify_basic_sum_contract<pauliprop::SortedPauliSum<Word>>();
}

TEST_CASE("Each backend preserves exact binary sums across insertion orders", "[T06]") {
    verify_random_insertion_order<pauliprop::HashPauliSum<Word>>();
    verify_random_insertion_order<pauliprop::SortedPauliSum<Word>>();
}

TEST_CASE("Sorted bulk replacement is atomic and preserves contribution order", "[T32]") {
    using pauliprop::Scalar;
    using pauliprop::SortedPauliSum;
    using pauliprop::Term;
    const auto x_word = Word::from_string("X");
    const auto z_word = Word::from_string("Z");
    SortedPauliSum<Word> sum;
    sum.add(x_word, 7.0);
    std::vector<Term<Word>> candidates{
        {z_word, 1e16},
        {x_word, 3.0},
        {z_word, -1e16},
        {z_word, 1.0},
    };
    sum.replace_contributions(candidates);
    CHECK((sum.find(x_word) == 3.0));
    CHECK((sum.find(z_word) == 1.0));
    CHECK((candidates.size() == 1));
    CHECK((candidates.front().coeff == 7.0));

    const auto large = std::numeric_limits<Scalar>::max();
    candidates = {{x_word, large}, {x_word, large}};
    CHECK_THROWS_AS(sum.replace_contributions(candidates), std::overflow_error);
    CHECK((sum.find(x_word) == 3.0));
    candidates = {{x_word, 1.0}, {Word::from_string("ZZ"), 2.0}};
    CHECK_THROWS_AS(sum.replace_contributions(candidates), std::invalid_argument);
    CHECK((sum.find(z_word) == 1.0));
}
