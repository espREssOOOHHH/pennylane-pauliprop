"""Reconstruct a bounded Pauli-sum variance from unweighted moments."""

from fractions import Fraction
from itertools import combinations, islice


class VariancePlan:
    def __init__(self, centered_terms):
        words = tuple(centered_terms)
        self.weights = tuple(Fraction(value) for value in centered_terms.values())
        indices = {word: index for index, word in enumerate(words)}
        self.pairs = []
        for (i, lhs), (j, rhs) in combinations(enumerate(words), 2):
            if lhs.commutes_with(rhs):
                [(word, phase)] = (lhs @ rhs).items()
                moment = (indices.setdefault(word, len(indices)), int(complex(phase).real))
            else:
                # The symmetrized product vanishes for an anticommuting pair.
                moment = None
            self.pairs.append((i, j, moment))
        self.words = tuple(indices)

    def evaluate(self, native_values):
        values = tuple(Fraction(value) for value in islice(native_values, len(self.words)))
        means = values[: len(self.weights)]
        total = sum(
            weight * weight * (1 - mean) * (1 + mean)
            for weight, mean in zip(self.weights, means, strict=True)
        )
        for i, j, moment in self.pairs:
            if abs(means[i]) == 1 or abs(means[j]) == 1:
                # A deterministic Pauli has zero covariance with every other term.
                continue
            symmetric = 0 if moment is None else values[moment[0]] * moment[1]
            total += 2 * self.weights[i] * self.weights[j] * (symmetric - means[i] * means[j])
        try:
            # Round once after accumulating the covariance of the binary64 inputs.
            return float(total)
        except OverflowError as error:
            raise OverflowError("Variance exceeds the finite FP64 range") from error
