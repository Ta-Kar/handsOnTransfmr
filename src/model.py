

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


class MultiHeadSelfAttention(nn.Module):
    """Обновляет представления токенов с помощью нескольких голов внимания."""

    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()

        if d_model <= 0:
            raise ValueError("d_model должен быть положительным числом.")
        if n_heads <= 0:
            raise ValueError("n_heads должен быть положительным числом.")
        if d_model % n_heads != 0:
            raise ValueError("d_model должен делиться на n_heads без остатка.")

        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        # Каждая проекция создаёт Q, K или V для всех голов сразу.
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)

        # Объединённый результат голов проходит через ещё одну проекцию.
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: входные векторы формы (batch, sequence_length, d_model).
            attention_mask: 1/True для настоящих токенов, 0/False для <PAD>.

        Returns:
            Выход формы (batch, sequence_length, d_model) и веса внимания
            формы (batch, n_heads, sequence_length, sequence_length).
        """
        if x.ndim != 3:
            raise ValueError("x должен иметь форму (batch, sequence_length, d_model).")
        if x.shape[-1] != self.d_model:
            raise ValueError(
                f"Последняя размерность x должна быть {self.d_model}, "
                f"получено {x.shape[-1]}."
            )

        batch_size, sequence_length, _ = x.shape

        # Получаем запросы, ключи и значения.
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        # Разделяем последнюю размерность на n_heads отдельных голов.
        # Было: (B, T, d_model). Становится: (B, H, T, head_dim).
        q = q.view(batch_size, sequence_length, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, sequence_length, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, sequence_length, self.n_heads, self.head_dim).transpose(1, 2)

        # Для каждого токена считаем совместимость его Query со всеми Key.
        scores = q @ k.transpose(-2, -1)
        scores = scores / (self.head_dim ** 0.5)

        if attention_mask is not None:
            if attention_mask.shape != (batch_size, sequence_length):
                raise ValueError(
                    "attention_mask должна иметь форму (batch, sequence_length)."
                )

            # True означает настоящий токен. Padding-позиции не должны
            # получать вес внимания как Key.
            valid_tokens = attention_mask.to(device=x.device, dtype=torch.bool)

            if not valid_tokens.any(dim=1).all():
                raise ValueError("В каждом примере должен быть хотя бы один настоящий токен.")

            padding_mask = ~valid_tokens[:, None, None, :]
            scores = scores.masked_fill(padding_mask, torch.finfo(scores.dtype).min)

        # Превращаем оценки в веса и собираем взвешенную сумму Value.
        attention_weights = torch.softmax(scores, dim=-1)
        context = attention_weights @ v

        # Объединяем головы обратно в размерность d_model.
        context = context.transpose(1, 2).contiguous()
        context = context.view(batch_size, sequence_length, self.d_model)

        return self.out_proj(context), attention_weights


class FeedForwardNetwork(nn.Module):
    """Двухслойная сеть, отдельно преобразующая представление каждого токена."""

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()

        if d_model <= 0 or d_ff <= 0:
            raise ValueError("d_model и d_ff должны быть положительными числами.")

        # Первый слой расширяет размерность: d_model -> d_ff.
        self.linear1 = nn.Linear(d_model, d_ff)

        # GELU добавляет нелинейность между двумя линейными слоями.
        self.activation = nn.GELU()

        # Второй слой возвращает исходную размерность: d_ff -> d_model.
        self.linear2 = nn.Linear(d_ff, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Применяет два линейных слоя с нелинейностью между ними."""
        hidden = self.linear1(x)
        hidden = self.activation(hidden)
        output = self.linear2(hidden)
        return output


class TransformerBlock(nn.Module):
    """Один блок Transformer: Attention и Feed Forward с нормализацией."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
    ) -> None:
        super().__init__()

        # Механизм многоголового внимания.
        self.attention = MultiHeadSelfAttention(d_model, n_heads)

        # Полносвязная сеть.
        self.feed_forward = FeedForwardNetwork(d_model, d_ff)

        # Два независимых слоя нормализации.
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Применяет Attention и Feed Forward с остаточными связями."""

        # Сначала нормализуем вход для механизма внимания.
        normalized_x = self.norm1(x)

        # Attention возвращает новые представления токенов и веса внимания.
        attention_output, attention_weights = self.attention(
            normalized_x,
            attention_mask,
        )

        # Сохраняем исходную информацию через остаточную связь.
        x = x + attention_output

        # Нормализуем результат перед Feed Forward.
        normalized_x = self.norm2(x)

        # Feed Forward преобразует каждый токен отдельно.
        ff_output = self.feed_forward(normalized_x)

        # Вторая остаточная связь.
        x = x + ff_output

        return x, attention_weights

class TransformerClassifier(nn.Module):
    """Transformer для классификации текстовых последовательностей."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        n_heads: int,
        d_ff: int,
        n_layers: int,
        max_seq_len: int,
        pad_idx: int,
        num_classes: int = 2,
    ) -> None:
        super().__init__()

        if n_layers <= 0:
            raise ValueError("n_layers должен быть положительным числом.")

        self.pad_idx = pad_idx

        # Преобразуем ID токенов в векторы.
        self.embedding = TokenAndPositionEmbedding(
            vocab_size,
            d_model,
            max_seq_len,
            pad_idx,
        )

        # Создаём несколько последовательных блоков Transformer.
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, d_ff)
            for _ in range(n_layers)
        ])

        # Финальный слой для классификации.
        self.classifier = nn.Linear(d_model, num_classes)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Преобразует последовательности токенов в оценки классов."""

        # Проверяем, что вход имеет форму (batch, sequence_length).
        if input_ids.ndim != 2:
            raise ValueError("input_ids должен иметь двумерную форму.")

        # True — настоящий токен, False — PAD.
        attention_mask = input_ids != self.pad_idx

        # В каждом примере должен быть хотя бы один настоящий токен.
        if not attention_mask.any(dim=1).all():
            raise ValueError("В последовательности не должно быть только PAD-токенов.")

        # Преобразуем ID токенов в векторы.
        x = self.embedding(input_ids)

        # Последовательно применяем все блоки Transformer.
        for block in self.blocks:
            x, _ = block(x, attention_mask)

        # Создаём маску для усреднения: 1 для настоящих токенов, 0 для PAD.
        pooling_mask = attention_mask.unsqueeze(-1).to(dtype=x.dtype)

        # Складываем представления настоящих токенов.
        summed_vectors = (x * pooling_mask).sum(dim=1)

        # Считаем количество настоящих токенов в каждом отзыве.
        valid_token_counts = pooling_mask.sum(dim=1)

        # Получаем одно среднее представление для каждого отзыва.
        pooled = summed_vectors / valid_token_counts

        # Получаем оценки двух классов.
        logits = self.classifier(pooled)

        return logits

