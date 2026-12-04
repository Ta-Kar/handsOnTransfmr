import unittest

from src.data import build_vocab, encode, tokenize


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


class BuildVocabTests(unittest.TestCase):
    def test_special_tokens_keep_reserved_ids(self):
        vocab = build_vocab(["The movie was good"])

        self.assertEqual(vocab["<PAD>"], 0)
        self.assertEqual(vocab["<UNK>"], 1)

    def test_vocab_keeps_most_frequent_tokens_within_limit(self):
        texts = [
            "good good movie",
            "bad movie",
            "good film",
        ]

        vocab = build_vocab(texts, max_vocab_size=4)

        self.assertEqual(len(vocab), 4)
        self.assertEqual(vocab["good"], 2)
        self.assertEqual(vocab["movie"], 3)
        self.assertNotIn("bad", vocab)
        self.assertNotIn("film", vocab)

    def test_vocab_with_only_special_tokens_for_empty_texts(self):
        vocab = build_vocab([], max_vocab_size=2)

        self.assertEqual(vocab, {"<PAD>": 0, "<UNK>": 1})

    def test_vocab_size_must_be_at_least_two(self):
        with self.assertRaises(ValueError):
            build_vocab(["some text"], max_vocab_size=1)


class EncodeTests(unittest.TestCase):
    def setUp(self):
        self.vocab = {
            "<PAD>": 0,
            "<UNK>": 1,
            "the": 2,
            "movie": 3,
            "was": 4,
            "good!": 5,
        }

    def test_known_tokens_are_converted_to_ids(self):
        encoded = encode("The movie was good!", self.vocab)

        self.assertEqual(encoded, [2, 3, 4, 5])

    def test_unknown_tokens_use_unk_id(self):
        encoded = encode("The film was great!", self.vocab)

        self.assertEqual(encoded, [2, 1, 4, 1])

    def test_long_sequences_are_truncated(self):
        encoded = encode(
            "The movie was good!",
            self.vocab,
            max_length=2,
        )

        self.assertEqual(encoded, [2, 3])

    def test_max_length_must_be_positive(self):
        with self.assertRaises(ValueError):
            encode("The movie", self.vocab, max_length=0)

    def test_empty_text_raises_value_error(self):
        with self.assertRaises(ValueError):
            encode("   ", self.vocab)


if __name__ == "__main__":
    unittest.main()
