import html
import re


def tokenize(text: str) -> list[str]:
    """Очищает простой HTML и разбивает текст на токены по пробелам."""

    # Приводим текст к нижнему регистру и декодируем HTML-сущности.
    text = html.unescape(text.lower())

    # Удаляем HTML-теги, например <br /> и <p>.
    text = re.sub(r"<[^>]+>", " ", text)

    # В первой версии считаем токеном последовательность между пробелами.
    return text.split()
