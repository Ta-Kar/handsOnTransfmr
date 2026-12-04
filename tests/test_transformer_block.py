import unittest

import torch

from src.model import TransformerBlock


class TransformerBlockTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.block = TransformerBlock(
            d_model=8,
            n_heads=2,
            d_ff=32,
        )

    def test_output_shapes(self):
        x = torch.randn(2, 4, 8)
        attention_mask = torch.tensor([
            [1, 1, 1, 0],
            [1, 1, 0, 0],
        ])

        output, attention_weights = self.block(x, attention_mask)

        self.assertEqual(tuple(output.shape), (2, 4, 8))
        self.assertEqual(tuple(attention_weights.shape), (2, 2, 4, 4))

    def test_attention_weights_sum_to_one(self):
        x = torch.randn(2, 4, 8)
        attention_mask = torch.tensor([
            [1, 1, 1, 0],
            [1, 1, 0, 0],
        ])

        _, attention_weights = self.block(x, attention_mask)

        row_sums = attention_weights.sum(dim=-1)
        expected = torch.ones_like(row_sums)
        self.assertTrue(torch.allclose(row_sums, expected, atol=1e-6))

    def test_padding_positions_receive_no_attention_as_keys(self):
        x = torch.randn(2, 4, 8)
        attention_mask = torch.tensor([
            [1, 1, 1, 0],
            [1, 1, 0, 0],
        ])

        _, attention_weights = self.block(x, attention_mask)

        # Последняя ось соответствует позициям Key.
        self.assertTrue(torch.all(attention_weights[0, :, :, 3] == 0))
        self.assertTrue(torch.all(attention_weights[1, :, :, 2:] == 0))

    def test_all_parameters_and_input_receive_gradients(self):
        x = torch.randn(2, 4, 8, requires_grad=True)
        attention_mask = torch.tensor([
            [1, 1, 1, 0],
            [1, 1, 0, 0],
        ])

        output, _ = self.block(x, attention_mask)
        loss = output.square().mean()
        loss.backward()

        self.assertIsNotNone(x.grad)

        parameters_without_gradients = [
            name
            for name, parameter in self.block.named_parameters()
            if parameter.grad is None
        ]
        self.assertEqual(parameters_without_gradients, [])

        for parameter in self.block.parameters():
            self.assertTrue(torch.isfinite(parameter.grad).all())


if __name__ == "__main__":
    unittest.main()
