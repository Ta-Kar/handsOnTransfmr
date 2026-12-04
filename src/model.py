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
        """Возвращает векторы для input_ids формы (размер пакета, длина последовательности)."""

        # ЗАДАЧА 3:
        # Получи размер пакета и длину последовательности из input_ids.shape.
        #
        # ЗАДАЧА 4:
        # Создай ID позиций: 0, 1, ..., sequence_length - 1.
        # Проверь, что они находятся на том же устройстве, что и input_ids.
        #
        # ЗАДАЧА 5:
        # Получи эмбеддинги токенов и эмбеддинги позиций.
        # Сложи их и верни результат.
        #
        # Ожидаемая форма результата:
        # (размер пакета, длина последовательности, d_model)

        raise NotImplementedError("Прямой проход пока не реализован.")
