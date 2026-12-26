"""Tests for word and character error rate."""

import unittest

from mt_eval.error_rate import (
    character_error_rate,
    edit_stats,
    word_error_rate,
)


class TestEditOperations(unittest.TestCase):
    def test_substitution(self):
        stats = edit_stats(["a", "b", "c"], ["a", "b", "d"])
        self.assertEqual((stats.substitutions, stats.deletions, stats.insertions), (1, 0, 0))
        self.assertAlmostEqual(stats.rate, 1 / 3)

    def test_deletion(self):
        stats = edit_stats(["a", "b", "c"], ["a", "b"])
        self.assertEqual((stats.substitutions, stats.deletions, stats.insertions), (0, 1, 0))

    def test_insertion(self):
        stats = edit_stats(["a", "b"], ["a", "b", "c"])
        self.assertEqual((stats.substitutions, stats.deletions, stats.insertions), (0, 0, 1))
        self.assertAlmostEqual(stats.rate, 0.5)

    def test_identical_has_no_edits(self):
        stats = edit_stats(["a", "b"], ["a", "b"])
        self.assertEqual(stats.distance, 0)
        self.assertEqual(stats.rate, 0.0)

    def test_empty_hypothesis_is_all_deletions(self):
        stats = edit_stats(["a", "b", "c"], [])
        self.assertEqual(stats.deletions, 3)
        self.assertAlmostEqual(stats.percentage, 100.0)

    def test_empty_reference_does_not_divide_by_zero(self):
        self.assertEqual(edit_stats([], []).rate, 0.0)

    def test_reordering_costs_more_than_one_edit(self):
        # There is no shift operation, so a moved word pays for itself twice.
        stats = edit_stats(["a", "b"], ["b", "a"])
        self.assertEqual(stats.distance, 2)


class TestCorpusLevel(unittest.TestCase):
    def test_word_error_rate_sums_edits_over_reference_tokens(self):
        stats = word_error_rate(["a b c", "d e"], ["a b d", "d e"])
        self.assertEqual(stats.distance, 1)
        self.assertEqual(stats.reference_length, 5)
        self.assertAlmostEqual(stats.percentage, 20.0)

    def test_character_error_rate_ignores_spaces(self):
        stats = character_error_rate(["ab c"], ["ab c"])
        self.assertEqual(stats.distance, 0)
        self.assertEqual(stats.reference_length, 3)

    def test_arabic_word_error_rate(self):
        stats = word_error_rate(["الترجمة الجيدة"], ["الترجمة جيدة"])
        self.assertEqual(stats.distance, 1)
        self.assertEqual(stats.reference_length, 2)

    def test_length_mismatch_raises(self):
        with self.assertRaises(ValueError):
            word_error_rate(["a"], ["a", "b"])


if __name__ == "__main__":
    unittest.main()
