"""Здесь будет находиться основная архитектура Transformer.

Реализуем модель постепенно: сначала слой эмбеддингов, затем остальные
компоненты. Не нужно заполнять все пропуски сразу.
"""

import torch
from torch import nn


class TokenAndPositionEmbedding(nn.Module):
    """Преобразует ID токенов в векторы с информацией о позиции."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        max_seq_len: int,
        pad_idx: int,
    ) -> None:
        super().__init__()

        # Таблица обучаемых векторов для токенов.
        # padding_idx указывает PyTorch, что вектор <PAD> не нужно обучать.
        self.token_embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=d_model,
            padding_idx=pad_idx,
        )

        # Отдельная обучаемая таблица векторов для позиций в последовательности.
        self.position_embedding = nn.Embedding(
            num_embeddings=max_seq_len,
            embedding_dim=d_model,
        )

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Преобразует ID токенов формы (batch, sequence_length) в векторы."""

        batch_size, sequence_length = input_ids.shape

        # Создаём номера позиций: 0, 1, ..., sequence_length - 1.
        # Они должны находиться на том же устройстве, что и входные ID.
        position_ids = torch.arange(
            sequence_length,
            device=input_ids.device,
        ).unsqueeze(0)

        # Получаем векторы токенов и векторы их позиций.
        token_vectors = self.token_embedding(input_ids)
        position_vectors = self.position_embedding(position_ids)

        # position_vectors имеет форму (1, sequence_length, d_model).
        # PyTorch автоматически повторяет её по batch при сложении.
        # Результат имеет форму (batch_size, sequence_length, d_model).
        return token_vectors + position_vectors
