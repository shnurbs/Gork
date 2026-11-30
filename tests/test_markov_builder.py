import unittest

from markov_builder import _clean_page_text


class CleanPageTextTests(unittest.TestCase):
    def test_removes_soft_hyphens_inside_words(self):
        self.assertEqual(_clean_page_text("prac\u00adtic\u00ades"), "practices")

    def test_joins_soft_hyphenated_word_across_lines(self):
        self.assertEqual(_clean_page_text("prac\u00ad\ntic\u00ades"), "practices")

    def test_joins_spaced_word_fragments(self):
        self.assertEqual(_clean_page_text("The prac tice is good."), "The practice is good.")

    def test_joins_three_spaced_word_fragments(self):
        self.assertEqual(_clean_page_text("prac tic es"), "practices")

    def test_preserves_valid_adjacent_words(self):
        self.assertEqual(_clean_page_text("a side"), "a side")


if __name__ == "__main__":
    unittest.main()