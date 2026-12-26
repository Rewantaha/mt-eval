"""Command line interface: score a hypothesis file against a reference file."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from typing import List, Sequence

from .report import CorpusScore, evaluate

__all__ = ["main", "read_lines", "format_report"]


def read_lines(path: str) -> List[str]:
    """Read a UTF-8 text file, one segment per line, keeping empty lines out."""
    with open(path, "r", encoding="utf-8-sig") as handle:
        return [line.rstrip("\n").rstrip("\r") for line in handle if line.strip()]


def format_report(score: CorpusScore, worst: int) -> str:
    lines: List[str] = []
    lines.append("Segments: %d" % score.segments)
    lines.append("")
    lines.append("Corpus scores")
    lines.append("  BLEU           %6.2f" % score.bleu.score)
    precisions = ", ".join(
        "%d-gram %.1f" % (order, value)
        for order, value in enumerate(score.bleu.precisions, start=1)
    )
    lines.append("                 %s" % (precisions or "no n-gram matches"))
    lines.append("  chrF (beta=%.0f)  %6.2f" % (score.chrf.beta, score.chrf.score))
    lines.append(
        "  WER            %6.1f%%  (S %d, D %d, I %d over %d reference tokens)"
        % (
            score.wer.percentage,
            score.wer.substitutions,
            score.wer.deletions,
            score.wer.insertions,
            score.wer.reference_length,
        )
    )
    lines.append("  CER            %6.1f%%" % score.cer.percentage)
    if score.worst:
        lines.append("")
        lines.append("Worst %d segments by chrF" % len(score.worst))
        for segment in score.worst:
            lines.append("  #%d  chrF %.1f  BLEU %.1f  WER %.1f%%" % (
                segment.index, segment.chrf, segment.bleu, segment.wer))
            lines.append("      ref: %s" % segment.reference)
            lines.append("      hyp: %s" % segment.hypothesis)
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mt_eval",
        description="Score machine translation output against a reference file.",
    )
    parser.add_argument("--reference", required=True, help="reference file, one segment per line")
    parser.add_argument("--hypothesis", required=True, help="system output, one segment per line")
    parser.add_argument(
        "--worst",
        type=int,
        default=5,
        help="how many of the worst segments to show by chrF (default 5, 0 to hide)",
    )
    parser.add_argument("--json", action="store_true", help="print the scores as JSON")
    parser.add_argument("--lowercase", action="store_true", help="score case-insensitively")
    parser.add_argument(
        "--tokenizer",
        choices=("word", "none", "char"),
        default="word",
        help="tokenization used by BLEU and WER (default word: punctuation split off)",
    )
    parser.add_argument(
        "--smoothing",
        choices=("none", "add-one", "exp"),
        default="add-one",
        help="BLEU smoothing (default add-one)",
    )
    parser.add_argument("--beta", type=float, default=2.0, help="chrF recall weight (default 2)")
    parser.add_argument(
        "--include-whitespace",
        action="store_true",
        help="count spaces as characters in chrF (default: drop them, as the WMT scripts do)",
    )
    parser.add_argument(
        "--word-order",
        type=int,
        default=0,
        help="word n-gram orders added to chrF, i.e. chrF++ (default 0)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        references = read_lines(args.reference)
        hypotheses = read_lines(args.hypothesis)
    except OSError as error:
        print("error: %s" % error, file=sys.stderr)
        return 2

    if len(references) != len(hypotheses):
        print(
            "error: %s has %d segments but %s has %d"
            % (args.reference, len(references), args.hypothesis, len(hypotheses)),
            file=sys.stderr,
        )
        return 2
    if not references:
        print("error: the reference file is empty", file=sys.stderr)
        return 2

    score = evaluate(
        references,
        hypotheses,
        worst=args.worst,
        lowercase=args.lowercase,
        tokenizer=args.tokenizer,
        smoothing=args.smoothing,
        beta=args.beta,
        word_order=args.word_order,
        include_whitespace=args.include_whitespace,
    )

    if args.json:
        payload = {
            "segments": score.segments,
            "bleu": asdict(score.bleu),
            "chrf": asdict(score.chrf),
            "wer": asdict(score.wer) | {"distance": score.wer.distance, "percentage": score.wer.percentage},
            "cer": asdict(score.cer) | {"distance": score.cer.distance, "percentage": score.cer.percentage},
            "worst": [asdict(segment) for segment in score.worst],
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(format_report(score, args.worst))
    return 0
