"""Word and character error rate.

Error rate is the edit distance between the hypothesis and the reference,
divided by the reference length. It is the only one of the three metrics here
that says *how much* has to change, which makes it the useful one for spotting
a bad segment in a long file. The operation counts (substitutions, deletions,
insertions) say what kind of damage: a translation that drops words shows up as
deletions, one that invents them as insertions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from .tokenize import tokenize

__all__ = ["EditStats", "edit_stats", "word_error_rate", "character_error_rate"]


@dataclass(frozen=True)
class EditStats:
    """Edit distance broken down by operation."""

    substitutions: int
    deletions: int
    insertions: int
    reference_length: int

    @property
    def distance(self) -> int:
        return self.substitutions + self.deletions + self.insertions

    @property
    def rate(self) -> float:
        """Error rate as a fraction: 0.25 means 25%."""
        return self.distance / self.reference_length if self.reference_length else 0.0

    @property
    def percentage(self) -> float:
        return 100.0 * self.rate

    def __str__(self) -> str:
        return "%.1f%%" % self.percentage


def edit_stats(reference: Sequence[str], hypothesis: Sequence[str]) -> EditStats:
    """Levenshtein distance between two token sequences, with operation counts."""
    reference_length = len(reference)
    hypothesis_length = len(hypothesis)

    # costs[i][j] = edit distance between reference[:i] and hypothesis[:j]
    costs = [[0] * (hypothesis_length + 1) for _ in range(reference_length + 1)]
    # back[i][j] = the operation that produced costs[i][j]:
    # "S"ubstitute, "D"elete from the reference, "I"nsert into the reference, "=" match
    back = [[""] * (hypothesis_length + 1) for _ in range(reference_length + 1)]

    for i in range(1, reference_length + 1):
        costs[i][0] = i
        back[i][0] = "D"
    for j in range(1, hypothesis_length + 1):
        costs[0][j] = j
        back[0][j] = "I"

    for i in range(1, reference_length + 1):
        for j in range(1, hypothesis_length + 1):
            if reference[i - 1] == hypothesis[j - 1]:
                costs[i][j] = costs[i - 1][j - 1]
                back[i][j] = "="
                continue
            substitution = costs[i - 1][j - 1] + 1
            deletion = costs[i - 1][j] + 1
            insertion = costs[i][j - 1] + 1
            best = min(substitution, deletion, insertion)
            costs[i][j] = best
            if best == substitution:
                back[i][j] = "S"
            elif best == deletion:
                back[i][j] = "D"
            else:
                back[i][j] = "I"

    substitutions = deletions = insertions = 0
    i, j = reference_length, hypothesis_length
    while i > 0 or j > 0:
        operation = back[i][j]
        if operation == "=":
            i -= 1
            j -= 1
        elif operation == "S":
            substitutions += 1
            i -= 1
            j -= 1
        elif operation == "D":
            deletions += 1
            i -= 1
        else:
            insertions += 1
            j -= 1

    return EditStats(
        substitutions=substitutions,
        deletions=deletions,
        insertions=insertions,
        reference_length=reference_length,
    )


def word_error_rate(
    references: Sequence[str],
    hypotheses: Sequence[str],
    tokenizer: str = "word",
    lowercase: bool = False,
) -> EditStats:
    """Corpus word error rate: total edits over total reference tokens."""
    if len(references) != len(hypotheses):
        raise ValueError("references and hypotheses must be the same length")
    substitutions = deletions = insertions = reference_length = 0
    for reference, hypothesis in zip(references, hypotheses):
        stats = edit_stats(
            tokenize(reference, mode=tokenizer, lowercase=lowercase),
            tokenize(hypothesis, mode=tokenizer, lowercase=lowercase),
        )
        substitutions += stats.substitutions
        deletions += stats.deletions
        insertions += stats.insertions
        reference_length += stats.reference_length
    return EditStats(substitutions, deletions, insertions, reference_length)


def character_error_rate(
    references: Sequence[str],
    hypotheses: Sequence[str],
    lowercase: bool = False,
) -> EditStats:
    """Corpus character error rate, ignoring spaces."""
    return word_error_rate(references, hypotheses, tokenizer="char", lowercase=lowercase)
