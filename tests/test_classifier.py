import unittest

import torch

from src.model import TransformerClassifier


class TransformerClassifierTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.model = TransformerClassifier(
            vocab_size=30,
            d_model=8,
            n_heads=2,
            d_ff=16,
            n_layers=2,
            max_seq_len=8,
            pad_idx=0,
        )

    def test_output_shape_and_finite_values(self):
        input_ids = torch.tensor([
            [3, 4, 5, 0],
            [6, 7, 0, 0],
        ])

        logits = self.model(input_ids)

        self.assertEqual(tuple(logits.shape), (2, 2))
        self.assertTrue(torch.isfinite(logits).all())

    def test_padding_does_not_change_prediction(self):
        self.model.eval()

        short_input = torch.tensor([[3, 4, 5, 0]])
        longer_padding = torch.tensor([[3, 4, 5, 0, 0, 0]])

        with torch.no_grad():
            short_logits = self.model(short_input)
            long_logits = self.model(longer_padding)

        self.assertTrue(torch.allclose(short_logits, long_logits, atol=1e-6))

    def test_all_padding_sequence_raises_value_error(self):
        input_ids = torch.tensor([
            [0, 0, 0],
            [3, 4, 0],
        ])

        with self.assertRaises(ValueError):
            self.model(input_ids)

    def test_input_must_be_two_dimensional(self):
        input_ids = torch.tensor([3, 4, 5])

        with self.assertRaises(ValueError):
            self.model(input_ids)

    def test_model_parameters_receive_gradients(self):
        input_ids = torch.tensor([
            [3, 4, 5, 0],
            [6, 7, 0, 0],
        ])

        logits = self.model(input_ids)
        loss = logits.square().mean()
        loss.backward()

        parameters_without_gradients = [
            name
            for name, parameter in self.model.named_parameters()
            if parameter.grad is None
        ]
        self.assertEqual(parameters_without_gradients, [])

        for parameter in self.model.parameters():
            self.assertTrue(torch.isfinite(parameter.grad).all())


if __name__ == "__main__":
    unittest.main()
