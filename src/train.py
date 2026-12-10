"""Обучение собственного Transformer-классификатора на IMDB."""

import argparse
import json
import random
from functools import partial
from pathlib import Path

import torch
from datasets import load_dataset
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from src.data import ReviewDataset, build_vocab, collate_batch
from src.model import TransformerClassifier


def set_seed(seed: int) -> None:
    """Фиксирует генераторы случайных чисел для воспроизводимости."""
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_loader(
    split,
    vocab: dict[str, int],
    batch_size: int,
    max_length: int,
    pad_idx: int,
    shuffle: bool,
    pin_memory: bool,
) -> DataLoader:
    """Создаёт DataLoader для одного раздела IMDB."""
    data = ReviewDataset(
        texts=split["text"],
        labels=split["label"],
        vocab=vocab,
        max_length=max_length,
    )
    collator = partial(collate_batch, pad_idx=pad_idx)

    return DataLoader(
        data,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collator,
        num_workers=0,
        pin_memory=pin_memory,
    )


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    loss_function: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[float, float]:
    """Выполняет одну эпоху обучения и возвращает loss и accuracy."""
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_examples = 0

    progress = tqdm(loader, desc="Обучение", leave=False)
    for input_ids, labels in progress:
        input_ids = input_ids.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model(input_ids)
        loss = loss_function(logits, labels)
        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_correct += (logits.argmax(dim=1) == labels).sum().item()
        total_examples += batch_size

        progress.set_postfix(loss=f"{loss.item():.4f}")

    return total_loss / total_examples, total_correct / total_examples


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    loss_function: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    """Оценивает модель без обновления её параметров."""
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_examples = 0

    for input_ids, labels in tqdm(loader, desc="Проверка", leave=False):
        input_ids = input_ids.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        logits = model(input_ids)
        loss = loss_function(logits, labels)

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_correct += (logits.argmax(dim=1) == labels).sum().item()
        total_examples += batch_size

    return total_loss / total_examples, total_correct / total_examples


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Обучение Transformer-классификатора на IMDB."
    )
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-vocab-size", type=int, default=20_000)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.epochs <= 0 or args.batch_size <= 0:
        raise ValueError("epochs и batch-size должны быть положительными.")
    if args.max_length <= 0 or args.learning_rate <= 0:
        raise ValueError("max-length и learning-rate должны быть положительными.")

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Устройство: {device}")

    print("Загружаем IMDB...")
    dataset = load_dataset("stanfordnlp/imdb")

    # Отделяем 10% обучающей выборки для выбора лучшей эпохи.
    splits = dataset["train"].train_test_split(
        test_size=0.1,
        seed=args.seed,
        stratify_by_column="label",
    )
    train_split = splits["train"]
    validation_split = splits["test"]
    test_split = dataset["test"]

    print("Строим словарь только по обучающим текстам...")
    vocab = build_vocab(
        train_split["text"],
        max_vocab_size=args.max_vocab_size,
    )
    pad_idx = vocab["<PAD>"]

    pin_memory = device.type == "cuda"
    train_loader = make_loader(
        train_split, vocab, args.batch_size, args.max_length,
        pad_idx, True, pin_memory,
    )
    validation_loader = make_loader(
        validation_split, vocab, args.batch_size, args.max_length,
        pad_idx, False, pin_memory,
    )
    test_loader = make_loader(
        test_split, vocab, args.batch_size, args.max_length,
        pad_idx, False, pin_memory,
    )

    model_config = {
        "vocab_size": len(vocab),
        "d_model": 64,
        "n_heads": 4,
        "d_ff": 256,
        "n_layers": 2,
        "max_seq_len": args.max_length,
        "pad_idx": pad_idx,
        "num_classes": 2,
    }
    model = TransformerClassifier(**model_config).to(device)

    loss_function = nn.CrossEntropyLoss()
    optimizer = AdamW(model.parameters(), lr=args.learning_rate)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.output_dir / "best_model.pt"
    vocab_path = args.output_dir / "vocab.json"

    best_validation_accuracy = -1.0
    best_state = None

    print(
        f"Обучающих отзывов: {len(train_split)} | "
        f"валидационных: {len(validation_split)} | "
        f"тестовых: {len(test_split)}"
    )
    print(f"Размер словаря: {len(vocab)} | Максимальная длина: {args.max_length}")

    for epoch in range(1, args.epochs + 1):
        print(f"\nЭпоха {epoch}/{args.epochs}")

        train_loss, train_accuracy = train_one_epoch(
            model, train_loader, loss_function, optimizer, device
        )
        validation_loss, validation_accuracy = evaluate(
            model, validation_loader, loss_function, device
        )

        print(
            f"Train loss: {train_loss:.4f} | "
            f"Train accuracy: {train_accuracy:.4f}"
        )
        print(
            f"Validation loss: {validation_loss:.4f} | "
            f"Validation accuracy: {validation_accuracy:.4f}"
        )

        # Сохраняем состояние с лучшей validation accuracy.
        if validation_accuracy > best_validation_accuracy:
            best_validation_accuracy = validation_accuracy
            best_state = {
                name: tensor.detach().cpu().clone()
                for name, tensor in model.state_dict().items()
            }
            torch.save(
                {
                    "model_state_dict": best_state,
                    "model_config": model_config,
                    "max_length": args.max_length,
                },
                checkpoint_path,
            )
            with vocab_path.open("w", encoding="utf-8") as file:
                json.dump(vocab, file, ensure_ascii=False)

            print("Сохранена лучшая модель.")

    if best_state is None:
        raise RuntimeError("Обучение не сохранило ни одного состояния модели.")

    # Тестовую выборку используем только для итоговой оценки.
    model.load_state_dict(best_state)
    test_loss, test_accuracy = evaluate(
        model, test_loader, loss_function, device
    )

    print("\nИтоговая оценка на тестовой выборке:")
    print(f"Test loss: {test_loss:.4f}")
    print(f"Test accuracy: {test_accuracy:.4f} ({test_accuracy:.1%})")
    print(f"Модель сохранена: {checkpoint_path}")
    print(f"Словарь сохранён: {vocab_path}")


if __name__ == "__main__":
    main()
