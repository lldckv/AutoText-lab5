"""Общие утилиты: чтение/запись JSONL, нормализация полей входных данных, токенизация.

Поля во входных JSONL могут называться по-разному — загрузчик понимает
распространённые варианты (см. ALIASES). Если у вас другие имена, добавьте их сюда.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterable

from razdel import tokenize as razdel_tokenize

# ---------------------------------------------------------------- JSONL I/O

def read_jsonl(path: str | Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{line_no}: некорректный JSON: {e}") from e
    return rows


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def append_jsonl(path: str | Path, row: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")

# ------------------------------------------------------- нормализация полей

ALIASES = {
    "doc_id": ["doc_id", "document_id", "docid", "id"],
    "doc_text": ["text", "content", "body", "document", "doc_text"],
    "title": ["title", "name", "doc_title"],
    "qid": ["qid", "question_id", "id", "qa_id"],
    "question": ["question", "query", "q", "question_text"],
    "q_doc_id": ["doc_id", "document_id", "docid", "source_doc_id"],
    "answer": ["answer", "gold_answer", "answers", "reference_answer"],
    "answerable": ["answerable", "is_answerable", "has_answer"],
    "evidence_ids": ["evidence_ids", "gold_evidence_ids", "evidence_paragraph_ids", "paragraph_ids"],
    "evidence_texts": ["evidence", "evidence_texts", "gold_evidence", "supporting_facts", "evidence_text"],
}

REFUSAL_MARKERS = {"", "нет ответа", "no answer", "unanswerable", "none", "null", "n/a", "нет"}


def pick(row: dict, key: str, default: Any = None) -> Any:
    for name in ALIASES[key]:
        if name in row and row[name] is not None:
            return row[name]
    return default


def as_list(x: Any) -> list:
    if x is None:
        return []
    if isinstance(x, list):
        return x
    return [x]


def normalize_document(row: dict, i: int) -> dict:
    """Два формата документа:
    1) {"doc_id", "text"} — сплошной текст, абзацы выделяет retrieve.py;
    2) {"doc_id", "paragraphs": [{"paragraph_id", "paragraph_index", "text"}, ...]} — абзацы и их id
       уже заданы; тогда используем их как есть (на них ссылаются золотые evidence в вопросах)."""
    doc_id = str(pick(row, "doc_id", f"doc{i:04d}"))
    title = pick(row, "title", "")
    if isinstance(row.get("paragraphs"), list):
        paras = []
        for j, p in enumerate(row["paragraphs"]):
            if isinstance(p, str):
                p = {"text": p}
            paras.append({
                "pid": str(p.get("paragraph_id") or p.get("pid") or p.get("id") or f"{doc_id}_p{j:03d}"),
                "idx": int(p.get("paragraph_index", j)),
                "text": str(p.get("text", "")),
            })
        return {"doc_id": doc_id, "title": title, "text": None, "paragraphs": paras}
    text = pick(row, "doc_text")
    if text is None:
        raise ValueError(f"Документ {doc_id}: нет ни поля paragraphs, ни поля с текстом ({ALIASES['doc_text']})")
    return {"doc_id": doc_id, "title": title, "text": str(text), "paragraphs": None}


def has_gold_fields(row: dict) -> bool:
    """Есть ли у вопроса разметка (train) или только текст вопроса (test)."""
    keys = ALIASES["answer"] + ALIASES["answerable"] + ALIASES["evidence_ids"] + ALIASES["evidence_texts"]
    return any(k in row for k in keys)


def normalize_question(row: dict, i: int) -> dict:
    has_gold = has_gold_fields(row)
    answers = [str(a) for a in as_list(pick(row, "answer")) if a is not None]
    answerable = pick(row, "answerable")
    if not has_gold:
        answerable = None   # test-вопрос: отвечаемость неизвестна, в метрики качества не идёт
    elif answerable is None:  # если флага нет — выводим из наличия ответа
        answerable = any(a.strip().lower() not in REFUSAL_MARKERS for a in answers)
    if isinstance(answerable, str):
        answerable = answerable.strip().lower() in {"true", "1", "yes", "да"}
    doc_id = pick(row, "q_doc_id")
    return {
        "qid": str(pick(row, "qid", f"q{i:04d}")),
        "question": str(pick(row, "question")),
        "doc_id": None if doc_id is None else str(doc_id),
        "has_gold": has_gold,
        "gold_answers": answers if answerable else [],
        "answerable": None if answerable is None else bool(answerable),
        "gold_evidence_ids": [str(x) for x in as_list(pick(row, "evidence_ids"))],
        "gold_evidence_texts": [str(x) for x in as_list(pick(row, "evidence_texts"))],
    }

# -------------------------------------------------------------- токенизация

RU_STOPWORDS = set("""
и в во не что он на я с со как а то все она так его но да ты к у же вы за бы по только ее её мне
было вот от меня еще ещё нет о из ему теперь когда даже ну вдруг ли если уже или ни быть был него до
вас нибудь опять уж вам ведь там потом себя ничего ей может они тут где есть надо ней для мы тебя
их чем была сам чтоб без будто чего раз тоже себе под будет ж тогда кто этот того потому этого какой
совсем ним здесь этом один почти мой тем чтобы нее неё сейчас были куда зачем всех никогда можно при
наконец два об другой хоть после над больше тот через эти нас про всего них какая много разве три
эту моя впрочем хорошо свою этой перед иногда лучше чуть том нельзя такой им более всегда конечно всю
между это которые который которая которое каком какие каких также является являются ли
""".split())

_WORD_RE = re.compile(r"\w", re.UNICODE)


def normalize_text(text: str) -> str:
    """Нижний регистр, ё→е, без пунктуации, одиночные пробелы (для сравнения ответов)."""
    text = text.lower().replace("ё", "е")
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


# Коды вида D12-104, D12_P05, D12-Ж: razdel режет их на части («d», «12-104»),
# а в документах они главное различие между абзацами — сохраняем код одним токеном.
CODE_RE = re.compile(r"(?<!\w)[A-Za-zА-Яа-яЁё]{1,4}\d+(?:[-_][0-9A-Za-zА-Яа-яЁё]+)*(?!\w)")


def _raw_tokens(text: str) -> list[str]:
    out, pos = [], 0
    for m in CODE_RE.finditer(text):
        out += [t.text for t in razdel_tokenize(text[pos:m.start()])]
        out.append(m.group(0))
        pos = m.end()
    out += [t.text for t in razdel_tokenize(text[pos:])]
    return out


def tokenize(text: str, remove_stopwords: bool = True, stem_prefix: int = 0, keep_codes: bool = True) -> list[str]:
    """Токенизация razdel (+ коды целиком). stem_prefix>0 — грубый «стемминг» обрезкой до N символов
    (дешёвый способ склеить словоформы русского языка без морфоанализатора); коды и числа не режутся."""
    out = []
    raws = _raw_tokens(text) if keep_codes else [t.text for t in razdel_tokenize(text)]
    for raw in raws:
        t = raw.lower().replace("ё", "е")
        if not _WORD_RE.search(t):
            continue  # пунктуация
        if remove_stopwords and t in RU_STOPWORDS:
            continue
        if stem_prefix and len(t) > stem_prefix and t.isalpha():
            t = t[:stem_prefix]
        out.append(t)
    return out


def approx_tokens(text: str) -> int:
    """Оценка числа токенов LLM, если API не вернул usage (≈ 1 токен на 3 символа для кириллицы)."""
    return max(1, round(len(text) / 3))
