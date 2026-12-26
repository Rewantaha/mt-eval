"""Evaluation metrics for machine translation, with Arabic in mind.

Three metrics, all implemented from the papers rather than wrapped around a
library, because the point of the project is to be able to explain them:

* BLEU (Papineni et al., 2002) - word n-gram precision with a brevity penalty
* chrF (Popovic, 2015) - character n-gram F-score, kinder to morphology
* WER / CER - edit distance against the reference

Typical use::

    from mt_eval import evaluate

    score = evaluate(references, hypotheses)
    print(score.bleu, score.chrf, score.wer)
"""

from .bleu import BleuScore, corpus_bleu, sentence_bleu
from .chrf import ChrfScore, corpus_chrf, sentence_chrf
from .error_rate import EditStats, character_error_rate, edit_stats, word_error_rate
from .report import CorpusScore, SegmentScore, evaluate
from .tokenize import PUNCTUATION, tokenize

__version__ = "1.0.0"

__all__ = [
    "BleuScore",
    "ChrfScore",
    "CorpusScore",
    "EditStats",
    "PUNCTUATION",
    "SegmentScore",
    "character_error_rate",
    "corpus_bleu",
    "corpus_chrf",
    "edit_stats",
    "evaluate",
    "sentence_bleu",
    "sentence_chrf",
    "tokenize",
    "word_error_rate",
]
