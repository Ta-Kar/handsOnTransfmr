import unittest

from src.data import tokenize


class TokenizeTests(unittest.TestCase):
    def test_lowercase_html_removal_and_whitespace_splitting(self):
        text = "The movie was GOOD!<br />I liked it."

        tokens = tokenize(text)

        self.assertEqual(
            tokens,
            ["the", "movie", "was", "good!", "i", "liked", "it."],
        )

    def test_html_entities_are_decoded(self):
        text = "Tom &amp; Jerry"

        tokens = tokenize(text)

        self.assertEqual(tokens, ["tom", "&", "jerry"])

    def test_multiple_html_tags_are_removed(self):
        text = "<p>A good film.</p><br /><div>Really good!</div>"

        tokens = tokenize(text)

        self.assertEqual(tokens, ["a", "good", "film.", "really", "good!"])


if __name__ == "__main__":
    unittest.main()
