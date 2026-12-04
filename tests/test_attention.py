import unittest

import torch

from src.model import MultiHeadSelfAttention


class MultiHeadSelfAttentionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.layer = MultiHeadSelfAttention(d_model=8, n_heads=2)

    def test_output_and_attention_weight_shapes(self):
        x = torch.randn(2, 4, 8)

        output, attention_weights = self.layer(x)

        self.assertEqual(tuple(output.shape), (2, 4, 8))
        self.assertEqual(tuple(attention_weights.shape), (2, 2, 4, 4))

    def test_attention_weights_sum_to_one(self):
        x = torch.randn(2, 4, 8)

        _, attention_weights = self.layer(x)

        row_sums = attention_weights.sum(dim=-1)
        expected = torch.ones_like(row_sums)
        self.assertTrue(torch.allclose(row_sums, expected, atol=1e-6))

    def test_padding_positions_receive_zero_attention(self):
        x = torch.randn(2, 4, 8)
        attention_mask = torch.tensor([
            [1, 1, 1, 0],
            [1, 1, 0, 0],
        ])

        _, attention_weights = self.layer(x, attention_mask)

        # Последняя ось соответствует позициям Key.
        self.assertTrue(torch.all(attention_weights[0, :, :, 3] == 0))
        self.assertTrue(torch.all(attention_weights[1, :, :, 2:] == 0))

    def test_d_model_must_be_divisible_by_number_of_heads(self):
        with self.assertRaises(ValueError):
            MultiHeadSelfAttention(d_model=10, n_heads=3)


if __name__ == "__main__":
    unittest.main()
