# Отчёт: BM25 + LLM для ответов на вопросы по документам

## 1. Данные

- документов: 30, абзацев: 720 (в среднем 76 символов на абзац)
- вопросов: 20, с разметкой: 0, из них answerable: 0, unanswerable: 0

## 2. Архитектура

1. `retrieve.py` — абзацы по пустым строкам (короткие заголовки приклеиваются к следующему абзацу, длинные режутся по предложениям `razdel.sentenize`); id = `{doc_id}_p{NNN}`, зависит только от документа и позиции абзаца в нём. Токенизация `razdel`, нижний регистр, ё→е, стоп-слова; `BM25Okapi`.
2. `generate.py` — один промпт (`prompts/answer_prompt.txt`) для обоих режимов: **rag** — top-5 BM25, **full** — все абзацы документа. Ответ → JSON → `pydantic.LLMAnswer`; проверяется согласованность полей и что все `evidence_ids` есть в переданном контексте; при ошибке — одна повторная попытка с текстом ошибки.
3. `evaluate.py` — метрики, сравнение, отбор ошибок, этот отчёт.

## 3. Retrieval до подключения LLM

| метрика | BM25 |
|---|---|
| n | 0 |

## 4. Сравнение режимов

| метрика | rag | full |
|---|---|---|
| n_questions | 20 | 20 |
| n_with_gold | 0 | 0 |
| valid_json_rate | 1.000 | 1.000 |
| retry_rate | 0.000 | 0.000 |
| invalid_evidence_id_rate | 0.000 | 0.000 |
| EM (answerable, отказ=0) | — | — |
| F1 (answerable, отказ=0) | — | — |
| answer_accuracy (answerable) | — | — |
| F1 (когда модель ответила) | — | — |
| evidence_precision | — | — |
| evidence_recall | — | — |
| evidence_f1 | — | — |
| evidence_hit | — | — |
| evidence_hit_text (с учётом дубликатов) | — | — |
| gold_in_context_rate | — | — |
| gold_in_context_text_rate | — | — |
| answerable_accuracy | — | — |
| refusal_rate | 0.500 | 0.500 |
| false_refusal_rate (среди answerable) | — | — |
| false_answer_rate (среди unanswerable) | — | — |
| refusal_precision | — | — |
| refusal_recall | — | — |
| latency_mean_s | 3.946 | 6.000 |
| latency_median_s | 4.030 | 3.249 |
| latency_p95_s | 5.606 | 11.624 |
| prompt_tokens_mean | 625.750 | 1371.650 |
| completion_tokens_mean | 27.000 | 29.800 |
| total_tokens_sum | 13055 | 28029 |
| tokens_estimated | False | False |

> Если `tokens_estimated = True`, API не вернул usage и токены оценены по длине текста.

**Выводы (заполнить):** TODO — где выше качество ответов и доказательств, как отличается доля отказов, во сколько раз отличаются токены и время.

## 5. Анализ ошибок

### 5.1 Ошибки retrieval (gold-абзац не попал в top-5)

Ошибок этой категории не найдено.

### 5.2 Ошибки LLM при наличии правильного абзаца в контексте

Ошибок этой категории не найдено.

### 5.3 Ошибки определения answerable

Ошибок этой категории не найдено.

## 6. Итоги и возможные улучшения

TODO
