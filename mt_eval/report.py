"""Put the three metrics together into one evaluation of a translation file."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Sequence

from .bleu import BleuScore, corpus_bleu, sentence_bleu
from .chrf import ChrfScore, corpus_chrf, sentence_chrf
from .error_rate import EditStats, character_error_rate, edit_stats, word_error_rate
from .tokenize import tokenize

__all__ = ["SegmentScore", "CorpusScore", "evaluate"]


@dataclass(frozen=True)
class SegmentScore:
    """One segment, scored on its own."""

    index: int  # 1-based, matching the line number in the input files
    reference: str
    hypothesis: str
    bleu: float
    chrf: float
    wer: float  # percentage

    def __str__(self) -> str:
        return "#%d  chrF %.1f  BLEU %.1f  WER %.1f%%" % (
            self.index,
            self.chrf,
            self.bleu,
            self.wer,
        )


@dataclass(frozen=True)
class CorpusScore:
    """Corpus-level scores plus the segments that did worst."""

    segments: int
    bleu: BleuScore
    chrf: ChrfScore
    wer: EditStats
    cer: EditStats
    worst: List[SegmentScore] = field(default_factory=list)


def evaluate(
    references: Sequence[str],
    hypotheses: Sequence[str],
    worst: int = 5,
    lowercase: bool = False,
    tokenizer: str = "word",
    smoothing: str = "add-one",
    beta: float = 2.0,
    word_order: int = 0,
    include_whitespace: bool = False,
) -> CorpusScore:
    """Score a whole file pair, and keep the ``worst`` segments by chrF.

    ``smoothing`` defaults to ``"add-one"``: without smoothing a corpus with a
    single segment missing one 4-gram scores zero, which hides every other
    difference.
    """
    if len(references) != len(hypotheses):
        raise ValueError(
            "reference and hypothesis files must have the same number of lines: %d != %d"
            % (len(references), len(hypotheses))
        )

    bleu = corpus_bleu(
        hypotheses,
        references,
        smoothing=smoothing,
        tokenizer=tokenizer,
        lowercase=lowercase,
    )
    chrf = corpus_chrf(
        hypotheses,
        references,
        beta=beta,
        word_order=word_order,
        lowercase=lowercase,
        include_whitespace=include_whitespace,
    )
    wer = word_error_rate(references, hypotheses, tokenizer=tokenizer, lowercase=lowercase)
    cer = character_error_rate(references, hypotheses, lowercase=lowercase)

    segment_scores: List[SegmentScore] = []
    for index, (reference, hypothesis) in enumerate(zip(references, hypotheses), start=1):
        segment_bleu = sentence_bleu(
            hypothesis,
            reference,
            smoothing=smoothing,
            tokenizer=tokenizer,
            lowercase=lowercase,
        )
        segment_chrf = sentence_chrf(
            hypothesis,
            reference,
            beta=beta,
            word_order=word_order,
            lowercase=lowercase,
            include_whitespace=include_whitespace,
        )
        segment_wer = edit_stats(
            tokenize(reference, mode=tokenizer, lowercase=lowercase),
            tokenize(hypothesis, mode=tokenizer, lowercase=lowercase),
        )
        segment_scores.append(
            SegmentScore(
                index=index,
                reference=reference,
                hypothesis=hypothesis,
                bleu=segment_bleu.score,
                chrf=segment_chrf.score,
                wer=segment_wer.percentage,
            )
        )

    worst_segments = sorted(segment_scores, key=lambda segment: segment.chrf)[:worst] if worst else []
    return CorpusScore(
        segments=len(references),
        bleu=bleu,
        chrf=chrf,
        wer=wer,
        cer=cer,
        worst=worst_segments,
    )
