"""Tests for the tokenizers."""

import unittest

from mt_eval.tokenize import normalise_whitespace, tokenize


class TestWordMode(unittest.TestCase):
    def test_splits_latin_punctuation(self):
        self.assertEqual(tokenize("Hello, world!"), ["Hello", ",", "world", "!"])

    def test_splits_arabic_punctuation(self):
        self.assertEqual(tokenize("مرحبا، بالعالم"), ["مرحبا", "،", "بالعالم"])

    def test_splits_arabic_question_mark(self):
        self.assertEqual(tokenize("كيف حالك؟"), ["كيف", "حالك", "؟"])

    def test_keeps_diacritics_inside_the_word(self):
        self.assertEqual(tokenize("مُحَمَّد"), ["مُحَمَّد"])

    def test_keeps_digits_attached(self):
        self.assertEqual(tokenize("سنة 2026"), ["سنة", "2026"])

    def test_empty_string(self):
        self.assertEqual(tokenize(""), [])

    def test_whitespace_only(self):
        self.assertEqual(tokenize("   \n\t "), [])

    def test_repeated_punctuation_is_separate_tokens(self):
        self.assertEqual(tokenize("ماذا؟!"), ["ماذا", "؟", "!"])

    def test_lowercase_option(self):
        self.assertEqual(tokenize("Hello World", lowercase=True), ["hello", "world"])

    def test_rejects_unknown_mode(self):
        with self.assertRaises(ValueError):
            tokenize("text", mode="syllable")


class TestOtherModes(unittest.TestCase):
    def test_none_keeps_punctuation_attached(self):
        self.assertEqual(tokenize("Hello, world!", mode="none"), ["Hello,", "world!"])

    def test_char_mode_drops_spaces(self):
        self.assertEqual(tokenize("a b", mode="char"), ["a", "b"])

    def test_char_mode_keeps_punctuation(self):
        self.assertEqual(tokenize("a,", mode="char"), ["a", ","])


class TestNormaliseWhitespace(unittest.TestCase):
    def test_collapses_and_trims(self):
        self.assertEqual(normalise_whitespace("  a \n\n b  "), "a b")


if __name__ == "__main__":
    unittest.main()
