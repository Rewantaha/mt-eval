"""Tests for the report that ties the metrics together."""

import unittest

from mt_eval.report import evaluate
from tests.helpers import example_pair


class TestEvaluate(unittest.TestCase):
    def setUp(self):
        self.references, self.hypotheses = example_pair()
        self.score = evaluate(self.references, self.hypotheses, worst=3)

    def test_counts_segments(self):
        self.assertEqual(self.score.segments, len(self.references))

    def test_scores_are_in_range(self):
        self.assertGreater(self.score.bleu.score, 0.0)
        self.assertLess(self.score.bleu.score, 100.0)
        self.assertGreater(self.score.chrf.score, 0.0)
        self.assertLess(self.score.chrf.score, 100.0)

    def test_worst_segments_are_sorted_by_chrf(self):
        chrf_scores = [segment.chrf for segment in self.score.worst]
        self.assertEqual(chrf_scores, sorted(chrf_scores))

    def test_worst_respects_the_limit(self):
        self.assertEqual(len(self.score.worst), 3)

    def test_worst_zero_returns_nothing(self):
        self.assertEqual(evaluate(self.references, self.hypotheses, worst=0).worst, [])

    def test_worst_segment_indices_are_one_based(self):
        self.assertTrue(all(1 <= segment.index <= len(self.references) for segment in self.score.worst))

    def test_length_mismatch_raises(self):
        with self.assertRaises(ValueError):
            evaluate(["a"], ["a", "b"])

    def test_identical_files_score_100(self):
        score = evaluate(self.references, self.references)
        self.assertAlmostEqual(score.bleu.score, 100.0, places=6)
        self.assertAlmostEqual(score.chrf.score, 100.0, places=6)
        self.assertEqual(score.wer.distance, 0)


if __name__ == "__main__":
    unittest.main()
