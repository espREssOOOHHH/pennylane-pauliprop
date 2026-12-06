#ifndef PENNYLANE_PAULIPROP_STORAGE_PAULI_SUM_HPP
#define PENNYLANE_PAULIPROP_STORAGE_PAULI_SUM_HPP

#include <pauliprop/algebra/pauli_word.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iterator>
#include <memory>
#include <memory_resource>
#include <optional>
#include <span>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace pauliprop {

template <typename Word> struct Term {
    Word word;
    Scalar coeff;
};

namespace detail {

inline void check_coefficient(Scalar coeff) {
    if (!std::isfinite(coeff)) {
        throw std::invalid_argument("PauliSum coefficients must be finite");
    }
}

[[nodiscard]] inline Scalar checked_sum(Scalar lhs, Scalar rhs) {
    const auto result = lhs + rhs;
    if (!std::isfinite(result)) {
        throw std::overflow_error("PauliSum coefficient accumulation overflowed");
    }
    return result;
}

inline void check_dimension(const std::optional<Wire>& expected, Wire actual) {
    if (expected && *expected != actual) {
        throw std::invalid_argument("PauliSum words must have the same wire count");
    }
}

// A tracked resource must also own the stable sort scratch.
template <typename Terms, typename Compare> void stable_sort_terms(Terms& terms, Compare less) {
    if constexpr (requires { terms.get_allocator().resource(); }) {
        if (terms.get_allocator().resource() != std::pmr::get_default_resource()) {
            Terms scratch{terms.get_allocator()};
            if (terms.size() > 1) {
                scratch.reserve(terms.size());
            }
            for (std::size_t run = 1; run < terms.size();) {
                scratch.clear();
                auto first = terms.cbegin();
                const auto last = terms.cend();
                while (first != last) {
                    const auto size = static_cast<std::size_t>(last - first);
                    const auto middle = first + static_cast<std::ptrdiff_t>(std::min(run, size));
                    const auto right = static_cast<std::size_t>(last - middle);
                    const auto end = middle + static_cast<std::ptrdiff_t>(std::min(run, right));
                    std::merge(first, middle, middle, end, std::back_inserter(scratch), less);
                    first = end;
                }
                terms.swap(scratch);
                if (run >= terms.size() - run) {
                    break;
                }
                run *= 2;
            }
            return;
        }
    }
    std::stable_sort(terms.begin(), terms.end(), less);
}

// Stable ordering preserves each word's insertion order during FP64 reduction.
// Preflight sums before compacting; reuse the vector's existing storage.
template <typename Terms> void canonicalize_terms(Terms& terms) {
    stable_sort_terms(terms, [](const auto& lhs, const auto& rhs) { return lhs.word < rhs.word; });
    Scalar accumulated = 0.0;
    for (std::size_t index = 0; index < terms.size(); ++index) {
        if (index == 0 || terms[index - 1].word != terms[index].word) {
            accumulated = 0.0;
        }
        accumulated = checked_sum(accumulated, terms[index].coeff);
    }

    std::size_t written = 0;
    for (std::size_t index = 0; index < terms.size(); ++index) {
        if (written != 0 && terms[written - 1].word == terms[index].word) {
            terms[written - 1].coeff += terms[index].coeff;
        } else {
            if (written != index) {
                terms[written] = terms[index];
            }
            ++written;
        }
    }
    terms.erase(terms.begin() + static_cast<std::ptrdiff_t>(written), terms.end());
    std::erase_if(terms, [](const auto& term) { return term.coeff == 0.0; });
}

} // namespace detail

// First successful add (including zero) fixes the dimension until clear().
// Invalid inputs and overflow leave the logical sum and dimension unchanged.
template <typename Word> class HashPauliSum {
  public:
    explicit HashPauliSum(std::pmr::memory_resource* memory = std::pmr::get_default_resource())
        : coefficients_{memory} {}

    void add(const Word& word, Scalar coeff) {
        detail::check_coefficient(coeff);
        const auto result = detail::checked_sum(find(word), coeff);
        coefficients_.insert_or_assign(word, result);
        num_wires_ = word.num_wires();
    }

    [[nodiscard]] Scalar find(const Word& word) const {
        detail::check_dimension(num_wires_, word.num_wires());
        const auto iterator = coefficients_.find(word);
        return iterator == coefficients_.end() ? 0.0 : iterator->second;
    }

    void canonicalize() {
        std::erase_if(coefficients_, [](const auto& entry) { return entry.second == 0.0; });
    }

    // The predicate sees merged, nonzero terms: Apply -> Merge -> Truncate.
    template <typename Predicate> void erase_if(Predicate predicate) {
        canonicalize();
        std::erase_if(coefficients_, [&predicate](const auto& entry) {
            return predicate(Term<Word>{entry.first, entry.second});
        });
    }

    // No materialization; hash iteration order is unspecified. References may be
    // used only during the callback. Do not mutate this sum from the callback.
    template <typename Visitor> void for_each_term(Visitor&& visitor) const {
        for (const auto& [word, coeff] : coefficients_) {
            if (coeff != 0.0) {
                visitor(word, coeff);
            }
        }
    }

    template <typename Terms> void snapshot_into(Terms& result) const {
        result.clear();
        result.reserve(coefficients_.size());
        for_each_term(
            [&result](const Word& word, Scalar coeff) { result.push_back({word, coeff}); });
        std::sort(result.begin(), result.end(),
                  [](const auto& lhs, const auto& rhs) { return lhs.word < rhs.word; });
    }

    [[nodiscard]] std::vector<Term<Word>> snapshot_terms() const {
        std::vector<Term<Word>> result;
        snapshot_into(result);
        return result;
    }

    [[nodiscard]] std::pmr::vector<Term<Word>>
    workspace_snapshot(std::pmr::memory_resource* memory) const {
        std::pmr::vector<Term<Word>> result{memory};
        snapshot_into(result);
        return result;
    }

    void exchange_contents(HashPauliSum& other) {
        if (coefficients_.get_allocator() != other.coefficients_.get_allocator()) {
            throw std::invalid_argument("PauliSum allocators must match before swapping");
        }
        coefficients_.swap(other.coefficients_);
        num_wires_.swap(other.num_wires_);
    }

    void clear() noexcept {
        coefficients_.clear();
        num_wires_.reset();
    }
    void reserve(std::size_t count) { coefficients_.reserve(count); }
    // Logical nonzero term count; independent of canonicalization state.
    [[nodiscard]] std::size_t size() const noexcept {
        return static_cast<std::size_t>(
            std::count_if(coefficients_.begin(), coefficients_.end(),
                          [](const auto& entry) { return entry.second != 0.0; }));
    }
    [[nodiscard]] std::size_t storage_size() const noexcept { return coefficients_.size(); }
    [[nodiscard]] std::optional<Wire> num_wires() const noexcept { return num_wires_; }

  private:
    std::pmr::unordered_map<Word, Scalar, PauliWordHash<Word>> coefficients_;
    std::optional<Wire> num_wires_;
};

template <typename Word, typename Allocator = std::allocator<Term<Word>>> class SortedPauliSum {
  public:
    using Terms = std::vector<Term<Word>, Allocator>;

    explicit SortedPauliSum(const Allocator& allocator = {}) : terms_{allocator} {}

    void add(const Word& word, Scalar coeff) {
        detail::check_coefficient(coeff);
        // Validate before appending, matching HashPauliSum's failure boundary.
        // A dirty vector currently requires a linear scan per insertion.
        static_cast<void>(detail::checked_sum(find(word), coeff));
        terms_.push_back({word, coeff});
        num_wires_ = word.num_wires();
        canonicalized_ = false;
    }

    // Sort and reduce a caller-owned staging buffer before committing it. On
    // failure this sum is unchanged; the staging buffer may have been reordered.
    // After success the caller receives the previous storage for reuse.
    void replace_contributions(Terms& staging) {
        if (terms_.get_allocator() != staging.get_allocator()) {
            throw std::invalid_argument("PauliSum staging allocator must match the destination");
        }
        std::optional<Wire> dimension;
        if (!staging.empty()) {
            dimension = staging.front().word.num_wires();
        }
        for (const auto& term : staging) {
            detail::check_dimension(dimension, term.word.num_wires());
            detail::check_coefficient(term.coeff);
        }
        detail::canonicalize_terms(staging);
        terms_.swap(staging);
        num_wires_ = dimension;
        canonicalized_ = true;
    }

    // Invalidation follows vector storage. Dirty sums must be canonicalized first.
    [[nodiscard]] std::span<const Term<Word>> canonical_terms() const {
        if (!canonicalized_) {
            throw std::logic_error("PauliSum canonical view requires a canonicalized sum");
        }
        return terms_;
    }

    [[nodiscard]] Scalar find(const Word& word) const {
        detail::check_dimension(num_wires_, word.num_wires());
        if (canonicalized_) {
            const auto iterator =
                std::lower_bound(terms_.begin(), terms_.end(), word,
                                 [](const auto& term, const auto& key) { return term.word < key; });
            return iterator != terms_.end() && iterator->word == word ? iterator->coeff : 0.0;
        }
        Scalar result = 0.0;
        for (const auto& term : terms_) {
            if (term.word == word) {
                result = detail::checked_sum(result, term.coeff);
            }
        }
        return result;
    }

    void canonicalize() {
        if (!canonicalized_) {
            detail::canonicalize_terms(terms_);
            canonicalized_ = true;
        }
    }

    template <typename Predicate> void erase_if(Predicate predicate) {
        canonicalize();
        std::erase_if(terms_, predicate);
    }

    // Canonical traversal allocates nothing; a dirty sum uses a sorted snapshot.
    // References expire after the callback; mutating this sum is not permitted.
    // Call canonicalize() before traversal in propagation hot paths.
    template <typename Visitor> void for_each_term(Visitor&& visitor) const {
        if (canonicalized_) {
            for (const auto& term : terms_) {
                visitor(term.word, term.coeff);
            }
            return;
        }
        const auto snapshot = snapshot_terms();
        for (const auto& term : snapshot) {
            visitor(term.word, term.coeff);
        }
    }

    [[nodiscard]] std::vector<Term<Word>> snapshot_terms() const {
        std::vector<Term<Word>> result(terms_.begin(), terms_.end());
        if (!canonicalized_) {
            detail::canonicalize_terms(result);
        }
        return result;
    }

    void clear() noexcept {
        terms_.clear();
        canonicalized_ = true;
        num_wires_.reset();
    }
    void reserve(std::size_t count) { terms_.reserve(count); }
    // Dirty size() materializes a canonical snapshot; storage_size() is O(1).
    [[nodiscard]] std::size_t size() const {
        return canonicalized_ ? terms_.size() : snapshot_terms().size();
    }
    [[nodiscard]] std::size_t storage_size() const noexcept { return terms_.size(); }
    [[nodiscard]] std::optional<Wire> num_wires() const noexcept { return num_wires_; }

  private:
    Terms terms_;
    bool canonicalized_ = true;
    std::optional<Wire> num_wires_;
};

} // namespace pauliprop

#endif // PENNYLANE_PAULIPROP_STORAGE_PAULI_SUM_HPP
