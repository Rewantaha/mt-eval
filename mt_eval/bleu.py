"""BLEU, implemented from Papineni et al. (2002).

BLEU compares a translation with one or more references by counting matching
n-grams and combining the precisions of orders 1 to N with a brevity penalty
that punishes output shorter than the reference. It is corpus-level: counts are
summed over all segments before the score is computed, so a sentence cannot
score well by luck.

Two knobs matter in practice and both are exposed here:

``smoothing``
    With ``"none"`` a single missing 4-gram anywhere in the corpus makes the
    whole score zero, which happens constantly on short segments. ``"add-one"``
    and ``"exp"`` are the usual fixes; ``"add-one"`` is the easy one to explain
    and the one used in the tests.

``tokenizer``
    Whitespace tokenization (``"none"``) matches a pre-tokenized file exactly.
    ``"word"`` splits punctuation off first, which is closer to what the
    published BLEU scores assume.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from math import exp, log
from typing import List, Sequence, Tuple, Union

from .tokenize import tokenize

__all__ = ["BleuScore", "corpus_bleu", "sentence_bleu"]

SMOOTHING_METHODS = ("none", "add-one", "exp")

Reference = Union[str, Sequence[str]]


@dataclass(frozen=True)
class BleuScore:
    """A BLEU score together with the numbers it was built from."""

    score: float
    precisions: Tuple[float, ...]  # percentage per n-gram order, 1..N
    brevity_penalty: float
    hypothesis_length: int
    reference_length: int
    order: int  # highest order actually used

    def __str__(self) -> str:
        return "%.2f" % self.score


def _ngram_counts(tokens: Sequence[str], n: int) -> Counter:
    return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def _normalise_references(references: Sequence[Reference]) -> List[List[str]]:
    """Accept one reference per segment, or a list of references per segment."""
    normalised: List[List[str]] = []
    for reference in references:
        if isinstance(reference, str):
            normalised.append([reference])
        else:
            normalised.append(list(reference))
    return normalised


def _closest_reference_length(hypothesis_length: int, reference_lengths: Sequence[int]) -> int:
    """The reference length used for the brevity penalty: the closest to the hypothesis."""
    return min(reference_lengths, key=lambda length: (abs(length - hypothesis_length), length))


def corpus_bleu(
    hypotheses: Sequence[str],
    references: Sequence[Reference],
    max_order: int = 4,
    smoothing: str = "none",
    tokenizer: str = "word",
    lowercase: bool = False,
) -> BleuScore:
    """Corpus BLEU over parallel lists of hypotheses and references.

    ``references[i]`` is either one reference string or a sequence of them.
    """
    if len(hypotheses) != len(references):
        raise ValueError(
            "hypotheses and references must be the same length: %d != %d"
            % (len(hypotheses), len(references))
        )
    if smoothing not in SMOOTHING_METHODS:
        raise ValueError("smoothing must be one of %s, got %r" % (SMOOTHING_METHODS, smoothing))
    if max_order < 1:
        raise ValueError("max_order must be at least 1")

    tokenised_hyps = [
        tokenize(hypothesis, mode=tokenizer, lowercase=lowercase) for hypothesis in hypotheses
    ]
    tokenised_refs = [
        [tokenize(reference, mode=tokenizer, lowercase=lowercase) for reference in segment_refs]
        for segment_refs in _normalise_references(references)
    ]

    hypothesis_length = 0
    reference_length = 0
    matches = [0] * (max_order + 1)
    totals = [0] * (max_order + 1)

    for hypothesis, segment_refs in zip(tokenised_hyps, tokenised_refs):
        if not segment_refs:
            raise ValueError("every segment needs at least one reference")
        hypothesis_length += len(hypothesis)
        reference_length += _closest_reference_length(
            len(hypothesis), [len(reference) for reference in segment_refs]
        )
        for order in range(1, max_order + 1):
            hypothesis_counts = _ngram_counts(hypothesis, order)
            if not hypothesis_counts:
                continue
            max_reference_counts: Counter = Counter()
            for reference in segment_refs:
                for ngram, count in _ngram_counts(reference, order).items():
                    if count > max_reference_counts[ngram]:
                        max_reference_counts[ngram] = count
            totals[order] += sum(hypothesis_counts.values())
            matches[order] += sum(
                min(count, max_reference_counts[ngram])
                for ngram, count in hypothesis_counts.items()
            )

    if hypothesis_length == 0:
        brevity_penalty = 0.0
    elif hypothesis_length > reference_length:
        brevity_penalty = 1.0
    else:
        brevity_penalty = exp(1.0 - reference_length / hypothesis_length)

    precisions: List[float] = []
    log_sum = 0.0
    used_orders = 0
    zero_precision = False
    for order in range(1, max_order + 1):
        if totals[order] == 0:
            break
        if smoothing == "add-one":
            precision = (matches[order] + 1) / (totals[order] + 1)
        elif matches[order] == 0:
            precision = 0.0 if smoothing == "none" else 1.0 / (2 ** order * totals[order])
        else:
            precision = matches[order] / totals[order]
        precisions.append(precision * 100)
        if precision <= 0.0:
            zero_precision = True
        else:
            log_sum += log(precision)
        used_orders += 1

    if used_orders == 0 or zero_precision or brevity_penalty == 0.0:
        score = 0.0
    else:
        score = brevity_penalty * exp(log_sum / used_orders) * 100

    return BleuScore(
        score=score,
        precisions=tuple(precisions),
        brevity_penalty=brevity_penalty,
        hypothesis_length=hypothesis_length,
        reference_length=reference_length,
        order=used_orders,
    )


def sentence_bleu(
    hypothesis: str,
    references: Reference,
    max_order: int = 4,
    smoothing: str = "add-one",
    tokenizer: str = "word",
    lowercase: bool = False,
) -> BleuScore:
    """BLEU for a single segment. Smoothing defaults to ``"add-one"`` here.

    A sentence rarely has a matching 4-gram, so unsmoothed sentence BLEU is
    zero most of the time and tells you nothing.
    """
    return corpus_bleu(
        [hypothesis],
        [references],
        max_order=max_order,
        smoothing=smoothing,
        tokenizer=tokenizer,
        lowercase=lowercase,
    )
