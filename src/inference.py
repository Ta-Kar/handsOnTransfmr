"""Загрузка обученного Transformer и предсказание тональности нового отзыва."""

import json
from pathlib import Path

import torch

from src.data import encode
from src.model import TransformerClassifier


def load_checkpoint(
    checkpoint_path: str | Path,
    device: str | torch.device | None = None,
) -> tuple[TransformerClassifier, dict[str, int], int, torch.device]:
    """Загружает веса модели и словарь, сохранённые скриптом src.train."""
    checkpoint_path = Path(checkpoint_path)

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)

    # Этот checkpoint создаётся нашим собственным скриптом обучения.
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    vocab_path = checkpoint_path.with_name("vocab.json")
    with vocab_path.open("r", encoding="utf-8") as file:
        vocab = json.load(file)

    model = TransformerClassifier(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    return model, vocab, int(checkpoint["max_length"]), device


@torch.no_grad()
def predict_sentiment(
    text: str,
    model: TransformerClassifier,
    vocab: dict[str, int],
    max_length: int,
    device: torch.device,
) -> tuple[str, float]:
    """Возвращает предсказанную метку (negative/positive) и её вероятность."""
    token_ids = encode(text, vocab, max_length=max_length)
    input_ids = torch.tensor([token_ids], dtype=torch.long, device=device)

    model.eval()
    logits = model(input_ids)
    probabilities = torch.softmax(logits, dim=1)[0]

    predicted_class = int(probabilities.argmax().item())
    labels = ("negative", "positive")
    confidence = float(probabilities[predicted_class].item())

    return labels[predicted_class], confidence
