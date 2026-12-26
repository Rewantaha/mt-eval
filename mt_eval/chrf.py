"""chrF, implemented from Popovic (2015).

chrF scores a translation by comparing character n-grams instead of words. The
motivation is morphological: Arabic, Turkish and Finnish express the same
meaning with different word forms, and word-level metrics count a correct
translation as completely wrong when the ending changes. Character n-grams
still find the shared stem.

Two details decide the number you get, and both are options here:

``beta``
    The F-score weights recall ``beta`` times as much as precision. The
    published recommendation is 2, so a translation that covers the reference
    but adds extra material is penalised less than one that leaves it out.

``word_order``
    With 0 this is plain chrF. Setting it to 1 or 2 adds word n-gram orders to
    the average, which is chrF++.

``include_whitespace``
    Off by default, which is the convention the WMT evaluation scripts use:
    spaces are dropped before character n-grams are counted, so a change in
    word spacing does not move the score. Turning it on counts spaces as
    ordinary characters.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import List, Sequence, Tuple

from .tokenize import PUNCTUATION, normalise_whitespace

__all__ = ["ChrfScore", "corpus_chrf", "sentence_chrf"]


@dataclass(frozen=True)
class ChrfScore:
    """A chrF score with the per-order F-scores behind it."""

    score: float
    char_order: int
    word_order: int
    beta: float
    include_whitespace: bool
    order_scores: Tuple[float, ...]

    def __str__(self) -> str:
        return "%.2f" % self.score


def _prepare(
    text: str, lowercase: bool, strip_punctuation: bool, include_whitespace: bool
) -> Tuple[str, List[str]]:
    """Return the string used for character n-grams, and the word list."""
    if lowercase:
        text = text.lower()
    if strip_punctuation:
        text = "".join(character for character in text if character not in PUNCTUATION)
    text = normalise_whitespace(text)
    words = text.split()
    return (text if include_whitespace else "".join(words)), words


def _char_counts(text: str, n: int) -> Counter:
    return Counter(text[i : i + n] for i in range(len(text) - n + 1))


def _word_counts(words: Sequence[str], n: int) -> Counter:
    return Counter(tuple(words[i : i + n]) for i in range(len(words) - n + 1))


def _matches(hypothesis_counts: Counter, reference_counts: Counter) -> int:
    return sum(
        min(count, reference_counts[ngram])
        for ngram, count in hypothesis_counts.items()
        if ngram in reference_counts
    )


def _split_word_punctuation(words: Sequence[str]) -> List[str]:
    """Detach punctuation stuck to the start or end of a word.

    Word n-grams are counted over words, so a comma glued to a word would make
    it a different word. The reference chrF++ implementation does the same; ours
    also knows the Arabic marks.
    """
    split: List[str] = []
    for word in words:
        if len(word) > 1:
            if word[-1] in PUNCTUATION:
                split.extend([word[:-1], word[-1]])
                continue
            if word[0] in PUNCTUATION:
                split.extend([word[0], word[1:]])
                continue
        split.append(word)
    return split


def _f_score(matches: int, hypothesis_total: int, reference_total: int, beta: float) -> float:
    precision = matches / hypothesis_total if hypothesis_total else 0.0
    recall = matches / reference_total if reference_total else 0.0
    if precision + recall == 0.0:
        return 0.0
    beta_squared = beta * beta
    return (1 + beta_squared) * precision * recall / (beta_squared * precision + recall)


def corpus_chrf(
    hypotheses: Sequence[str],
    references: Sequence[str],
    char_order: int = 6,
    word_order: int = 0,
    beta: float = 2.0,
    lowercase: bool = False,
    strip_punctuation: bool = False,
    include_whitespace: bool = False,
) -> ChrfScore:
    """Corpus-level chrF. Counts are summed over segments before scoring."""
    if len(hypotheses) != len(references):
        raise ValueError(
            "hypotheses and references must be the same length: %d != %d"
            % (len(hypotheses), len(references))
        )
    if char_order < 1:
        raise ValueError("char_order must be at least 1")
    if beta <= 0:
        raise ValueError("beta must be positive")

    # Per order: [matches, hypothesis total, reference total]
    stats: List[List[int]] = [[0, 0, 0] for _ in range(char_order + word_order)]

    for hypothesis, reference in zip(hypotheses, references):
        prepared_hypothesis, hypothesis_words = _prepare(
            hypothesis, lowercase, strip_punctuation, include_whitespace
        )
        prepared_reference, reference_words = _prepare(
            reference, lowercase, strip_punctuation, include_whitespace
        )
        for order in range(1, char_order + 1):
            hypothesis_counts = _char_counts(prepared_hypothesis, order)
            reference_counts = _char_counts(prepared_reference, order)
            stats[order - 1][0] += _matches(hypothesis_counts, reference_counts)
            stats[order - 1][1] += sum(hypothesis_counts.values())
            stats[order - 1][2] += sum(reference_counts.values())
        if word_order:
            hypothesis_words = _split_word_punctuation(hypothesis_words)
            reference_words = _split_word_punctuation(reference_words)
            for order in range(1, word_order + 1):
                index = char_order + order - 1
                hypothesis_counts = _word_counts(hypothesis_words, order)
                reference_counts = _word_counts(reference_words, order)
                stats[index][0] += _matches(hypothesis_counts, reference_counts)
                stats[index][1] += sum(hypothesis_counts.values())
                stats[index][2] += sum(reference_counts.values())

    order_scores = tuple(
        _f_score(matches, hypothesis_total, reference_total, beta)
        for matches, hypothesis_total, reference_total in stats
    )
    # Average over the orders that actually exist in the data. A short segment
    # has no 6-grams, and counting those absent orders as zero would make an
    # exact match score 50.
    effective = [
        _f_score(matches, hypothesis_total, reference_total, beta)
        for matches, hypothesis_total, reference_total in stats
        if hypothesis_total > 0 and reference_total > 0
    ]
    score = 100.0 * sum(effective) / len(effective) if effective else 0.0
    return ChrfScore(
        score=score,
        char_order=char_order,
        word_order=word_order,
        beta=beta,
        include_whitespace=include_whitespace,
        order_scores=order_scores,
    )


def sentence_chrf(
    hypothesis: str,
    reference: str,
    char_order: int = 6,
    word_order: int = 0,
    beta: float = 2.0,
    lowercase: bool = False,
    strip_punctuation: bool = False,
    include_whitespace: bool = False,
) -> ChrfScore:
    """chrF for a single segment."""
    return corpus_chrf(
        [hypothesis],
        [reference],
        char_order=char_order,
        word_order=word_order,
        beta=beta,
        lowercase=lowercase,
        strip_punctuation=strip_punctuation,
        include_whitespace=include_whitespace,
    )
