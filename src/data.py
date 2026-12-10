import html
import re
from collections import Counter

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset


def tokenize(text: str) -> list[str]:
    """Очищает простой HTML и разбивает текст на токены по пробелам."""

    # Приводим текст к нижнему регистру и декодируем HTML-сущности.
    text = html.unescape(text.lower())

    # Удаляем HTML-теги, например <br /> и <p>.
    text = re.sub(r"<[^>]+>", " ", text)

    # В первой версии считаем токеном последовательность между пробелами.
    return text.split()


def build_vocab(
    texts: list[str],
    max_vocab_size: int = 20_000,
) -> dict[str, int]:
    """Строит словарь по наиболее частым токенам обучающих текстов."""

    if max_vocab_size < 2:
        raise ValueError("Размер словаря должен быть не меньше 2.")

    # Считаем, сколько раз каждый токен встречается в текстах.
    token_counts = Counter()
    for text in texts:
        token_counts.update(tokenize(text))

    # ID 0 и 1 всегда закреплены за специальными токенами.
    vocab = {
        "<PAD>": 0,
        "<UNK>": 1,
    }

    # Два места уже заняты специальными токенами.
    most_common_tokens = token_counts.most_common(max_vocab_size - 2)

    # Присваиваем остальным токенам последовательные ID.
    for token, _ in most_common_tokens:
        vocab[token] = len(vocab)

    return vocab


def encode(
    text: str,
    vocab: dict[str, int],
    max_length: int = 256,
) -> list[int]:
    """Преобразует текст в ID токенов и обрезает длинные последовательности."""

    if max_length <= 0:
        raise ValueError("max_length должен быть положительным числом.")
    if "<UNK>" not in vocab:
        raise ValueError("В словаре должен быть специальный токен <UNK>.")

    # Сначала разбиваем текст на токены.
    tokens = tokenize(text)

    if not tokens:
        raise ValueError("Текст не содержит токенов.")

    # Неизвестные слова заменяем на ID токена <UNK>.
    token_ids = [vocab.get(token, vocab["<UNK>"]) for token in tokens]

    # Обрезаем слишком длинный текст до заданной длины.
    return token_ids[:max_length]


class ReviewDataset(Dataset):
    """Текстовый датасет отзывов, закодированных в последовательности token ID."""

    def __init__(
        self,
        texts: list[str],
        labels: list[int],
        vocab: dict[str, int],
        max_length: int = 256,
    ) -> None:
        if len(texts) != len(labels):
            raise ValueError("Количество текстов должно совпадать с количеством меток.")
        if max_length <= 0:
            raise ValueError("max_length должен быть положительным числом.")
        if "<PAD>" not in vocab or "<UNK>" not in vocab:
            raise ValueError("В словаре должны быть токены <PAD> и <UNK>.")

        self.texts = texts
        self.labels = labels
        self.vocab = vocab
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        token_ids = encode(
            self.texts[index],
            self.vocab,
            max_length=self.max_length,
        )
        input_ids = torch.tensor(token_ids, dtype=torch.long)
        label = int(self.labels[index])

        return input_ids, label


def collate_batch(
    batch: list[tuple[torch.Tensor, int]],
    pad_idx: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Объединяет отзывы в батч и динамически добавляет PAD до длины самого длинного."""

    if not batch:
        raise ValueError("Нельзя собрать пустой batch.")

    sequences, labels = zip(*batch)

    input_ids = pad_sequence(
        sequences,
        batch_first=True,
        padding_value=pad_idx,
    )
    labels_tensor = torch.tensor(labels, dtype=torch.long)

    return input_ids, labels_tensor

