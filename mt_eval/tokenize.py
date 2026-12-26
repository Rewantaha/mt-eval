"""Tokenizers shared by the metrics.

Three modes:

``"none"``
    Split on whitespace and nothing else, so punctuation stays attached to the
    word it follows. This is what a pre-tokenized file already looks like.
``"word"``
    Split words and punctuation into separate tokens. Arabic punctuation
    (``، ؛ ؟``) is treated exactly like its Latin counterpart, which matters
    because most Arabic text runs the comma straight into the word.
``"char"``
    Every non-space character becomes its own token. Used by character-level
    error rate.
"""

from __future__ import annotations

import re
from typing import List, Sequence

__all__ = ["PUNCTUATION", "TOKENIZERS", "tokenize", "tokenize_corpus", "normalise_whitespace"]

# ASCII punctuation plus the Arabic and general-typography marks that show up
# in translation data: Arabic comma/semicolon/question mark, percent, decimal
# and thousands separators, ellipsis, guillemets, and the Urdu full stop.
PUNCTUATION = frozenset(
    "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~"
    "\u00ab\u00bb\u2026\u060c\u061b\u061f\u066a\u066b\u066c\u06d4"
)

TOKENIZERS = ("none", "word", "char")

_WHITESPACE = re.compile(r"\s+")


def tokenize(text: str, mode: str = "word", lowercase: bool = False) -> List[str]:
    """Split ``text`` into tokens according to ``mode``."""
    if mode not in TOKENIZERS:
        raise ValueError("mode must be one of %s, got %r" % (TOKENIZERS, mode))
    if lowercase:
        text = text.lower()
    if mode == "none":
        return text.split()
    if mode == "char":
        return [character for character in text if not character.isspace()]

    tokens: List[str] = []
    buffer: List[str] = []
    for character in text:
        if character.isspace():
            if buffer:
                tokens.append("".join(buffer))
                buffer = []
        elif character in PUNCTUATION:
            if buffer:
                tokens.append("".join(buffer))
                buffer = []
            tokens.append(character)
        else:
            buffer.append(character)
    if buffer:
        tokens.append("".join(buffer))
    return tokens


def tokenize_corpus(
    lines: Sequence[str], mode: str = "word", lowercase: bool = False
) -> List[List[str]]:
    """Tokenize every line of a corpus."""
    return [tokenize(line, mode=mode, lowercase=lowercase) for line in lines]


def normalise_whitespace(text: str) -> str:
    """Collapse runs of whitespace to one space and trim the ends."""
    return _WHITESPACE.sub(" ", text).strip()
