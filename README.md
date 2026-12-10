# IMDB Sentiment Classifier

Небольшой encoder Transformer на PyTorch. По тексту англоязычного отзыва модель предсказывает его тональность: `negative` или `positive`.

## Данные

Используется датасет [stanfordnlp/imdb](https://huggingface.co/datasets/stanfordnlp/imdb): 25 000 отзывов для обучения и 25 000 для тестирования. Из обучающей части 10% выделяется под валидацию:

- обучение — 22 500 отзывов;
- валидация — 2 500 отзывов;
- тест — 25 000 отзывов.

Словарь строится только по обучающим текстам.

## Архитектура

- обучаемые эмбеддинги токенов и позиций, размерность 64;
- два Transformer-блока, в каждом четыре головы self-attention;
- Feed Forward: 64 → 256 → 64, активация GELU;
- LayerNorm и residual connections;
- Masked Mean Pooling и линейный слой на два класса.

Основные слои Transformer реализованы в `src/model.py` на PyTorch; готовый `nn.Transformer` не используется.

## Запуск

Установить зависимости:

```bash
pip install -r requirements.txt
```

Запустить обучение:

```bash
python -m src.train
```

По умолчанию обучение идёт 2 эпохи, batch size — 32, максимальная длина отзыва — 256 токенов. Если доступна CUDA, скрипт использует GPU.

После обучения в папке `artifacts/` сохраняются `best_model.pt` и `vocab.json`.

## Предсказание

```python
from src.inference import load_checkpoint, predict_sentiment

model, vocab, max_length, device = load_checkpoint(
    "artifacts/best_model.pt"
)

label, confidence = predict_sentiment(
    "The movie was surprisingly good.",
    model,
    vocab,
    max_length,
    device,
)

print(label, confidence)
```

Модель рассчитана на англоязычные отзывы в стиле IMDb. Она классифицирует переданный текст, а не определяет качество фильма по названию.

## Результат

На отдельной тестовой выборке из 25 000 отзывов:

- Accuracy — **77,74%**;
- Macro F1 — **77,66%**;
- Test loss — **0,4690**.

Это результат базовой модели: она уже различает тональность отзывов, но всё ещё допускает ошибки.
