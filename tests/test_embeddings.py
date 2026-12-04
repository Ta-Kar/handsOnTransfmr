import unittest

import torch

from src.model import TokenAndPositionEmbedding


class TokenAndPositionEmbeddingTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.layer = TokenAndPositionEmbedding(
            vocab_size=10,
            d_model=8,
            max_seq_len=6,
            pad_idx=0,
        )

    def test_output_shape(self):
        input_ids = torch.tensor([
            [1, 2, 0],
            [3, 4, 5],
        ])

        output = self.layer(input_ids)

        self.assertEqual(tuple(output.shape), (2, 3, 8))

    def test_position_embeddings_distinguish_positions(self):
        # Один и тот же токен на двух позициях должен получить
        # разные итоговые векторы за счёт позиционных эмбеддингов.
        with torch.no_grad():
            self.layer.token_embedding.weight[1].zero_()
            self.layer.position_embedding.weight[0].zero_()
            self.layer.position_embedding.weight[1].fill_(1.0)

        input_ids = torch.tensor([[1, 1]])
        output = self.layer(input_ids)

        self.assertFalse(torch.allclose(output[0, 0], output[0, 1]))

    def test_padding_token_embedding_has_no_gradient(self):
        input_ids = torch.tensor([[1, 0, 2]])

        output = self.layer(input_ids)
        output.sum().backward()

        pad_gradient = self.layer.token_embedding.weight.grad[0]
        self.assertTrue(torch.equal(pad_gradient, torch.zeros_like(pad_gradient)))


if __name__ == "__main__":
    unittest.main()
