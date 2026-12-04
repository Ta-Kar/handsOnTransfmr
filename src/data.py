import html
import re
from collections import Counter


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

