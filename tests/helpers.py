"""Shared test data: the example file pair, loaded from examples/."""

import os

HERE = os.path.dirname(os.path.abspath(__file__))
EXAMPLES = os.path.join(os.path.dirname(HERE), "examples")


def _read(name):
    with open(os.path.join(EXAMPLES, name), encoding="utf-8") as handle:
        return [line.strip() for line in handle if line.strip()]


def example_pair():
    """Return (references, hypotheses) from the example files."""
    return _read("reference.ar.txt"), _read("hypothesis.ar.txt")
