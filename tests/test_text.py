import unittest

import synth  # noqa: F401  (sets the path)
from autolyrics.text import tokenize, words


class Words(unittest.TestCase):
    def test_lowercase_and_apostrophes(self):
        self.assertEqual(words("I've Been Waiting, Lord!"), ["i've", "been", "waiting", "lord"])

    def test_stage_directions_are_not_sung(self):
        self.assertEqual(words("Holy holy (x2) [Chorus]"), ["holy", "holy"])

    def test_numbers_become_words(self):
        self.assertEqual(words("10,000 reasons"), ["ten", "thousand", "reasons"])
        self.assertEqual(words("Psalm 23"), ["psalm", "twenty", "three"])

    def test_curly_apostrophe_and_ampersand(self):
        self.assertEqual(words("You’re mine & I’m yours"), ["you're", "mine", "and", "i'm", "yours"])

    def test_accents_fold(self):
        self.assertEqual(words("café"), ["cafe"])

    def test_empty(self):
        self.assertEqual(words("  ...  "), [])


class Tokens(unittest.TestCase):
    def test_prefers_fewest_pieces(self):
        index = {"▁grace": 1, "▁gr": 2, "ace": 3, "▁g": 4, "r": 5}
        self.assertEqual(tokenize("grace", index), [1])

    def test_falls_back_to_letters(self):
        v = synth.vocab()
        self.assertEqual(len(tokenize("cat", v.index)), 3)


if __name__ == "__main__":
    unittest.main()
