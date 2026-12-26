"""Tests for the command line interface."""

import json
import os
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLES = os.path.join(ROOT, "examples")


def run_cli(*arguments):
    return subprocess.run(
        [sys.executable, "-m", "mt_eval", *arguments],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )


class TestCli(unittest.TestCase):
    def test_prints_a_text_report(self):
        result = run_cli(
            "--reference", os.path.join(EXAMPLES, "reference.ar.txt"),
            "--hypothesis", os.path.join(EXAMPLES, "hypothesis.ar.txt"),
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("BLEU", result.stdout)
        self.assertIn("chrF", result.stdout)
        self.assertIn("WER", result.stdout)

    def test_json_output_parses(self):
        result = run_cli(
            "--reference", os.path.join(EXAMPLES, "reference.ar.txt"),
            "--hypothesis", os.path.join(EXAMPLES, "hypothesis.ar.txt"),
            "--json",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        payload = json.loads(result.stdout)
        self.assertEqual(payload["segments"], 12)
        self.assertGreater(payload["chrf"]["score"], 0)
        self.assertIn("worst", payload)

    def test_worst_zero_hides_segments(self):
        result = run_cli(
            "--reference", os.path.join(EXAMPLES, "reference.ar.txt"),
            "--hypothesis", os.path.join(EXAMPLES, "hypothesis.ar.txt"),
            "--worst", "0",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("Worst", result.stdout)

    def test_missing_file_exits_two(self):
        result = run_cli(
            "--reference", "does-not-exist.txt",
            "--hypothesis", os.path.join(EXAMPLES, "hypothesis.ar.txt"),
        )
        self.assertEqual(result.returncode, 2)

    def test_line_count_mismatch_exits_two(self):
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as handle:
            handle.write("سطر واحد فقط\n")
            path = handle.name
        try:
            result = run_cli(
                "--reference", os.path.join(EXAMPLES, "reference.ar.txt"),
                "--hypothesis", path,
            )
            self.assertEqual(result.returncode, 2)
            self.assertIn("segments", result.stderr)
        finally:
            os.unlink(path)


if __name__ == "__main__":
    unittest.main()
