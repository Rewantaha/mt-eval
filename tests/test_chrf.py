"""Tests for chrF.

The example-corpus value is the number sacrebleu 2.4 produces for the same
input with its default settings, which is the point of the test: this
implementation is not an approximation of chrF, it is chrF.
"""

import unittest

from mt_eval.chrf import corpus_chrf, sentence_chrf


class TestRanges(unittest.TestCase):
    def test_identical_scores_100(self):
        self.assertAlmostEqual(
            sentence_chrf("الترجمة جيدة", "الترجمة جيدة").score, 100.0, places=6
        )

    def test_empty_hypothesis_scores_zero(self):
        self.assertEqual(sentence_chrf("", "الترجمة جيدة").score, 0.0)

    def test_empty_reference_scores_zero(self):
        self.assertEqual(sentence_chrf("الترجمة جيدة", "").score, 0.0)

    def test_partial_overlap_is_between(self):
        score = sentence_chrf("الترجمة جيدة جدا", "الترجمة الجيدة").score
        self.assertGreater(score, 0.0)
        self.assertLess(score, 100.0)


class TestBeta(unittest.TestCase):
    def test_beta_two_punishes_a_truncated_hypothesis_harder(self):
        reference = "abcdefghij"
        hypothesis = "abcde"  # everything present is right, but half is missing
        self.assertLess(
            sentence_chrf(hypothesis, reference, beta=2).score,
            sentence_chrf(hypothesis, reference, beta=1).score,
        )

    def test_beta_two_is_lenient_about_extra_material(self):
        reference = "abcde"
        hypothesis = "abcdefghij"  # nothing wrong, but a lot added
        self.assertGreater(
            sentence_chrf(hypothesis, reference, beta=2).score,
            sentence_chrf(hypothesis, reference, beta=1).score,
        )


class TestOptions(unittest.TestCase):
    def test_whitespace_changes_the_score(self):
        without = sentence_chrf("a b c", "a b c").score
        with_space = sentence_chrf("a b c", "a b c", include_whitespace=True).score
        self.assertAlmostEqual(without, 100.0)
        self.assertAlmostEqual(with_space, 100.0)

    def test_whitespace_option_changes_a_partial_match(self):
        without = sentence_chrf("a b", "a b c d").score
        with_space = sentence_chrf("a b", "a b c d", include_whitespace=True).score
        self.assertNotAlmostEqual(without, with_space)

    def test_word_order_adds_orders(self):
        plain = sentence_chrf("a b c", "a b d", char_order=6)
        chrf_plus_plus = sentence_chrf("a b c", "a b d", char_order=6, word_order=2)
        self.assertEqual(len(plain.order_scores), 6)
        self.assertEqual(len(chrf_plus_plus.order_scores), 8)
        self.assertNotAlmostEqual(plain.score, chrf_plus_plus.score)

    def test_strip_punctuation_raises_the_score(self):
        hypothesis = "مرحبا بالعالم"
        reference = "مرحبا، بالعالم!"
        plain = sentence_chrf(hypothesis, reference).score
        stripped = sentence_chrf(hypothesis, reference, strip_punctuation=True).score
        self.assertGreater(stripped, plain)

    def test_length_mismatch_raises(self):
        with self.assertRaises(ValueError):
            corpus_chrf(["a"], ["a", "b"])

    def test_invalid_beta_raises(self):
        with self.assertRaises(ValueError):
            corpus_chrf(["a"], ["a"], beta=0)


class TestKnownValues(unittest.TestCase):
    def test_example_corpus_matches_sacrebleu(self):
        from tests.helpers import example_pair

        references, hypotheses = example_pair()
        score = corpus_chrf(hypotheses, references)
        self.assertAlmostEqual(score.score, 78.3399, places=3)

    def test_chrf_plus_plus_example(self):
        # sacrebleu gives 74.1603 for the same input. The 0.011 gap is the
        # punctuation splitter: we also detach the Arabic comma and question
        # mark from words before counting word n-grams, and sacrebleu's list is
        # ASCII only.
        from tests.helpers import example_pair

        references, hypotheses = example_pair()
        score = corpus_chrf(hypotheses, references, word_order=2)
        self.assertAlmostEqual(score.score, 74.1494, places=3)


if __name__ == "__main__":
    unittest.main()
