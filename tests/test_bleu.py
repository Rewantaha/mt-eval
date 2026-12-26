"""Tests for BLEU.

The exact numbers here were checked against sacrebleu 2.4 running with
``tokenize="none"`` and ``smooth_method="add-k"``; see the README.
"""

import unittest

from mt_eval.bleu import corpus_bleu, sentence_bleu


class TestIdentical(unittest.TestCase):
    def test_identical_corpus_scores_100(self):
        score = corpus_bleu(["a b c d"], ["a b c d"], tokenizer="none")
        self.assertAlmostEqual(score.score, 100.0, places=6)

    def test_identical_multi_segment_corpus_scores_100(self):
        hypotheses = ["a b c d", "e f g h"]
        references = ["a b c d", "e f g h"]
        self.assertAlmostEqual(corpus_bleu(hypotheses, references, tokenizer="none").score, 100.0)

    def test_identical_arabic_scores_100(self):
        sentence = "الترجمة الجيدة تحتاج إلى فهم السياق"
        self.assertAlmostEqual(corpus_bleu([sentence], [sentence]).score, 100.0)


class TestDisjoint(unittest.TestCase):
    def test_no_overlap_scores_zero(self):
        score = corpus_bleu(["a b c d"], ["w x y z"], tokenizer="none")
        self.assertEqual(score.score, 0.0)

    def test_smoothing_rescues_a_missing_order(self):
        hypotheses = ["a b c d e f"]
        references = ["v w x y z q"]  # nothing matches at any order
        self.assertEqual(corpus_bleu(hypotheses, references, tokenizer="none").score, 0.0)
        smoothed = corpus_bleu(
            hypotheses, references, tokenizer="none", smoothing="add-one"
        )
        self.assertGreater(smoothed.score, 0.0)
        self.assertLess(smoothed.score, 100.0)


class TestBrevityPenalty(unittest.TestCase):
    def test_short_output_is_penalised(self):
        # Every hypothesis n-gram matches, but the output is half the reference
        # length, so the brevity penalty is exp(1 - 4/2) = exp(-1) = 0.3679.
        score = corpus_bleu(["a b"], ["a b c d"], max_order=2, tokenizer="none")
        self.assertAlmostEqual(score.brevity_penalty, 0.367879, places=6)
        self.assertAlmostEqual(score.score, 36.7879, places=3)

    def test_longer_output_has_no_penalty(self):
        score = corpus_bleu(["a b c d e f"], ["a b c d"], tokenizer="none")
        self.assertEqual(score.brevity_penalty, 1.0)


class TestStructure(unittest.TestCase):
    def test_multiple_references_take_the_best_match(self):
        score = corpus_bleu(
            ["a b c d"], [["a b c d", "w x y z"]], tokenizer="none"
        )
        self.assertAlmostEqual(score.score, 100.0)

    def test_short_corpus_uses_only_available_orders(self):
        score = corpus_bleu(["a b"], ["a b"], max_order=4, tokenizer="none")
        self.assertEqual(score.order, 2)
        self.assertAlmostEqual(score.score, 100.0)

    def test_precisions_are_percentages(self):
        score = corpus_bleu(["a b c d"], ["a b c x"], tokenizer="none")
        self.assertTrue(all(0.0 <= value <= 100.0 for value in score.precisions))
        self.assertEqual(len(score.precisions), score.order)

    def test_length_mismatch_raises(self):
        with self.assertRaises(ValueError):
            corpus_bleu(["a"], ["a", "b"])

    def test_unknown_smoothing_raises(self):
        with self.assertRaises(ValueError):
            corpus_bleu(["a b"], ["a b"], smoothing="magic")

    def test_empty_hypothesis_scores_zero(self):
        self.assertEqual(corpus_bleu([""], ["a b"], tokenizer="none").score, 0.0)


class TestSentenceBleu(unittest.TestCase):
    def test_sentence_bleu_defaults_to_smoothing(self):
        score = sentence_bleu("الترجمة جيدة", "الترجمة الجيدة")
        self.assertGreater(score.score, 0.0)

    def test_sentence_bleu_matches_corpus_bleu(self):
        hypothesis, reference = "a b c d", "a b c d"
        self.assertAlmostEqual(
            sentence_bleu(hypothesis, reference, tokenizer="none").score,
            corpus_bleu([hypothesis], [reference], tokenizer="none", smoothing="add-one").score,
        )


class TestKnownValue(unittest.TestCase):
    """The example corpus, cross-checked against sacrebleu."""

    def test_example_corpus_bleu(self):
        from tests.helpers import example_pair

        references, hypotheses = example_pair()
        score = corpus_bleu(
            hypotheses, references, tokenizer="none", smoothing="add-one"
        )
        # sacrebleu 2.4 with tokenize="none", smooth_method="add-k" gives 41.26:
        # it leaves unigram precision unsmoothed, which costs 0.04 here.
        self.assertAlmostEqual(score.score, 41.2982, places=3)


if __name__ == "__main__":
    unittest.main()
