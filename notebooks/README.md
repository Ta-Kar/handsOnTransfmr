# Учебные ноутбуки

Учебная последовательность для поэтапного знакомства с компонентами Transformer. Открывай блокноты по порядку: каждый следующий опирается на понятия из предыдущих.

| № | Блокнот | Тема |
|---|---|---|
| 01 | [project setup](01_project_setup.ipynb) | Подготовка рабочей среды и структуры проекта |
| 02 | [tensor basics](02_tensor_basics.ipynb) | Тензоры, формы и базовые операции PyTorch |
| 03 | [text to numbers](03_text_to_numbers.ipynb) | Токенизация, словарь, token ID, PAD и UNK |
| 04 | [embeddings](04_embeddings.ipynb) | Преобразование ID токенов в векторы |
| 05 | [positional encoding](05_positional_encoding.ipynb) | Информация о позициях токенов |
| 06 | [self-attention](06_self_attention.ipynb) | Query, Key, Value и механизм внимания |
| 07 | [multi-head attention](07_multi_head_attention.ipynb) | Несколько голов внимания и padding mask |

Эти ноутбуки — учебные материалы и эксперименты. Основная реализация модели находится в папке `src/`, а автоматические проверки — в `tests/`.

Чтобы открыть ноутбук в Google Colab, открой файл на GitHub и нажми **Open in Colab**, если для него доступен соответствующий бейдж.
