#ifndef PENNYLANE_PAULIPROP_STORAGE_PAULI_SUM_HPP
#define PENNYLANE_PAULIPROP_STORAGE_PAULI_SUM_HPP

#include <pauliprop/algebra/pauli_word.hpp>

#include <algorithm>
#include <cstddef>
#include <unordered_map>
#include <utility>
#include <vector>

namespace pauliprop {

template <typename Word> struct Term {
    Word word;
    Scalar coeff;
};

template <typename Word> class HashPauliSum {
  public:
    void add(const Word& word, Scalar coeff) { coefficients_[word] += coeff; }

    [[nodiscard]] Scalar find(const Word& word) const {
        const auto iterator = coefficients_.find(word);
        return iterator == coefficients_.end() ? 0.0 : iterator->second;
    }

    void canonicalize() {
        std::erase_if(coefficients_, [](const auto& entry) { return entry.second == 0.0; });
    }

    template <typename Predicate> void erase_if(Predicate predicate) {
        std::erase_if(coefficients_, [&predicate](const auto& entry) {
            return predicate(Term<Word>{entry.first, entry.second});
        });
    }

    [[nodiscard]] std::vector<Term<Word>> terms() const {
        std::vector<Term<Word>> result;
        result.reserve(coefficients_.size());
        for (const auto& [word, coeff] : coefficients_) {
            if (coeff != 0.0) {
                result.push_back({word, coeff});
            }
        }
        std::sort(result.begin(), result.end(),
                  [](const auto& lhs, const auto& rhs) { return lhs.word < rhs.word; });
        return result;
    }

    void clear() noexcept { coefficients_.clear(); }
    void reserve(std::size_t count) { coefficients_.reserve(count); }
    [[nodiscard]] std::size_t size() const noexcept { return coefficients_.size(); }

  private:
    std::unordered_map<Word, Scalar, PauliWordHash<Word>> coefficients_;
};

template <typename Word> class SortedPauliSum {
  public:
    void add(const Word& word, Scalar coeff) {
        terms_.push_back({word, coeff});
        canonicalized_ = false;
    }

    [[nodiscard]] Scalar find(const Word& word) const {
        Scalar result = 0.0;
        if (canonicalized_) {
            const auto iterator =
                std::lower_bound(terms_.begin(), terms_.end(), word,
                                 [](const auto& term, const auto& key) { return term.word < key; });
            return iterator != terms_.end() && iterator->word == word ? iterator->coeff : 0.0;
        }
        for (const auto& term : terms_) {
            if (term.word == word) {
                result += term.coeff;
            }
        }
        return result;
    }

    void canonicalize() {
        if (canonicalized_) {
            return;
        }
        std::stable_sort(terms_.begin(), terms_.end(),
                         [](const auto& lhs, const auto& rhs) { return lhs.word < rhs.word; });
        std::vector<Term<Word>> merged;
        merged.reserve(terms_.size());
        for (const auto& term : terms_) {
            if (!merged.empty() && merged.back().word == term.word) {
                merged.back().coeff += term.coeff;
            } else {
                merged.push_back(term);
            }
        }
        std::erase_if(merged, [](const auto& term) { return term.coeff == 0.0; });
        terms_ = std::move(merged);
        canonicalized_ = true;
    }

    template <typename Predicate> void erase_if(Predicate predicate) {
        std::erase_if(terms_, [&predicate](const auto& term) { return predicate(term); });
        canonicalized_ = false;
    }

    [[nodiscard]] std::vector<Term<Word>> terms() const {
        if (canonicalized_) {
            return terms_;
        }
        auto result = terms_;
        std::stable_sort(result.begin(), result.end(),
                         [](const auto& lhs, const auto& rhs) { return lhs.word < rhs.word; });
        std::vector<Term<Word>> merged;
        merged.reserve(result.size());
        for (const auto& term : result) {
            if (!merged.empty() && merged.back().word == term.word) {
                merged.back().coeff += term.coeff;
            } else {
                merged.push_back(term);
            }
        }
        std::erase_if(merged, [](const auto& term) { return term.coeff == 0.0; });
        return merged;
    }

    void clear() noexcept {
        terms_.clear();
        canonicalized_ = true;
    }
    void reserve(std::size_t count) { terms_.reserve(count); }
    [[nodiscard]] std::size_t size() const noexcept { return terms_.size(); }

  private:
    std::vector<Term<Word>> terms_;
    bool canonicalized_ = true;
};

} // namespace pauliprop

#endif // PENNYLANE_PAULIPROP_STORAGE_PAULI_SUM_HPP
