"""Участник 1: сегментация документов на абзацы, стабильные идентификаторы, BM25, top-k.

Запуск:
    python retrieve.py --docs data/documents.jsonl --questions data/questions.jsonl --out outputs

Создаёт:
    outputs/paragraphs.jsonl          — все абзацы с id
    outputs/questions_prepared.jsonl  — вопросы с золотыми id абзацев
    outputs/retrieval.jsonl           — top-k абзацев для каждого вопроса
и печатает recall@k доказательных абзацев (до подключения LLM).
"""
from __future__ import annotations

import argparse
import hashlib
import re
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi
from razdel import sentenize

from common import (normalize_document, normalize_question, normalize_text,
                    read_jsonl, tokenize, write_jsonl)

# ----------------------------------------------------------------- сегментация

def split_paragraphs(text: str, max_chars: int = 1500, min_chars: int = 40) -> list[str]:
    """Делит текст на абзацы.

    1. Границы абзацев — пустые строки. Если их нет вовсе, абзац = строка.
    2. Короткие фрагменты без точки в конце (заголовки) приклеиваются к следующему абзацу,
       чтобы ключевые слова заголовка участвовали в поиске.
    3. Слишком длинные абзацы режутся по границам предложений (razdel.sentenize).
    Функция детерминирована: одинаковый текст → одинаковое разбиение.
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    blocks = re.split(r"\n\s*\n", text)
    if len(blocks) == 1:
        blocks = text.split("\n")
    blocks = [re.sub(r"\s+", " ", b).strip() for b in blocks]
    blocks = [b for b in blocks if b]

    merged: list[str] = []
    carry = ""
    for b in blocks:
        is_header = len(b) < min_chars and not b.endswith((".", "!", "?", "…", ";", ":"))
        if is_header:
            carry = f"{carry} {b}".strip()
            continue
        merged.append(f"{carry} {b}".strip() if carry else b)
        carry = ""
    if carry:  # заголовок в самом конце
        if merged:
            merged[-1] = f"{merged[-1]} {carry}"
        else:
            merged.append(carry)

    result: list[str] = []
    for p in merged:
        if len(p) <= max_chars:
            result.append(p)
            continue
        chunk = ""
        for s in sentenize(p):
            if chunk and len(chunk) + 1 + len(s.text) > max_chars:
                result.append(chunk)
                chunk = s.text
            else:
                chunk = f"{chunk} {s.text}".strip()
        if chunk:
            result.append(chunk)
    return result


def make_pid(doc_id: str, idx: int) -> str:
    """Стабильный id: зависит только от doc_id и порядкового номера абзаца в документе
    (не от других документов и не от порядка файлов)."""
    return f"{doc_id}_p{idx:03d}"


def segment_documents(docs: list[dict], max_chars: int = 1500, min_chars: int = 40) -> list[dict]:
    paragraphs = []
    seen_docs = set()
    for d in docs:
        if d["doc_id"] in seen_docs:
            raise ValueError(f"Дублирующийся doc_id: {d['doc_id']}")
        seen_docs.add(d["doc_id"])
        if d.get("paragraphs"):  # абзацы и id уже даны во входных данных — сохраняем их
            items = [(p["pid"], p["idx"], re.sub(r"\s+", " ", p["text"]).strip()) for p in d["paragraphs"]]
        else:
            items = [(make_pid(d["doc_id"], i), i, t)
                     for i, t in enumerate(split_paragraphs(d["text"], max_chars, min_chars))]
        for pid, idx, text in items:
            if not text:
                continue
            paragraphs.append({
                "pid": pid, "doc_id": d["doc_id"], "idx": idx, "title": d.get("title", ""), "text": text,
                "sha1": hashlib.sha1(text.encode("utf-8")).hexdigest()[:12],
            })
    pids = [p["pid"] for p in paragraphs]
    dup = {x for x in pids if pids.count(x) > 1}
    if dup:
        raise ValueError(f"Неуникальные id абзацев: {sorted(dup)[:10]}")
    return paragraphs


def gold_groups(gold_pids: list[str], paragraphs: list[dict]) -> list[list[str]]:
    """Для каждого золотого абзаца — все абзацы с идентичным текстом (дубликаты в корпусе).
    Нужна для «текстовой» метрики: найден дубликат золотого абзаца = информация найдена."""
    by_sha: dict[str, list[str]] = {}
    sha_of = {}
    for p in paragraphs:
        by_sha.setdefault(p["sha1"], []).append(p["pid"])
        sha_of[p["pid"]] = p["sha1"]
    return [by_sha.get(sha_of.get(g), [g]) for g in gold_pids]

# --------------------------------------------- привязка золотых доказательств

def _overlap(a: str, b: str) -> float:
    ta, tb = set(tokenize(a, remove_stopwords=True)), set(tokenize(b, remove_stopwords=True))
    return len(ta & tb) / len(ta) if ta else 0.0


def map_gold_evidence(q: dict, paragraphs: list[dict], by_pid: dict, threshold: float = 0.6) -> tuple[list[str], list[str]]:
    """Возвращает (gold_pids, warnings).

    Если в вопросе уже есть id абзацев в нашем формате — используем их.
    Иначе ищем абзац для каждой золотой цитаты: сначала точное вхождение
    (после нормализации), затем максимальное пересечение лексики ≥ threshold.
    Поиск ограничен документом вопроса, если doc_id известен.
    """
    warnings = []
    ids = [i for i in q["gold_evidence_ids"] if i in by_pid]
    if q["gold_evidence_ids"] and len(ids) < len(q["gold_evidence_ids"]):
        warnings.append(f"не найдены id: {sorted(set(q['gold_evidence_ids']) - set(ids))}")
    if ids:
        return ids, warnings

    pool = [p for p in paragraphs if q["doc_id"] is None or p["doc_id"] == q["doc_id"]]
    pids: list[str] = []
    for ev in q["gold_evidence_texts"]:
        nev = normalize_text(ev)
        exact = [p["pid"] for p in pool if nev and (nev in normalize_text(p["text"]) or normalize_text(p["text"]) in nev)]
        if exact:
            pids.extend(exact)
            continue
        best = max(pool, key=lambda p: _overlap(ev, p["text"]), default=None)
        if best is not None and _overlap(ev, best["text"]) >= threshold:
            pids.append(best["pid"])
        else:
            warnings.append(f"цитата не привязана к абзацу: {ev[:60]!r}")
    return list(dict.fromkeys(pids)), warnings

# ------------------------------------------------------------------------ BM25

class BM25Retriever:
    def __init__(self, paragraphs: list[dict], k1: float = 1.5, b: float = 0.75,
                 stem_prefix: int = 0, index_titles: bool = True, keep_codes: bool = True):
        self.paragraphs = paragraphs
        self.stem_prefix = stem_prefix
        self.keep_codes = keep_codes
        # doc_id добавляется в индекс абзаца: вопрос «Для документа D03: …» получает совпадение
        # по токену d03, даже если в самом тексте абзаца код документа не упоминается
        corpus = [tokenize(f"{p['doc_id']} " + (p["title"] + " " if index_titles and p.get("title") else "")
                           + p["text"], stem_prefix=stem_prefix, keep_codes=keep_codes) for p in paragraphs]
        # пустой абзац ломает BM25Okapi (деление на 0 в avgdl) — подставляем заглушку
        corpus = [toks or ["<empty>"] for toks in corpus]
        self.bm25 = BM25Okapi(corpus, k1=k1, b=b)
        self.doc_index = np.array([p["doc_id"] for p in paragraphs])

    def scores(self, query: str) -> np.ndarray:
        return self.bm25.get_scores(tokenize(query, stem_prefix=self.stem_prefix, keep_codes=self.keep_codes))

    def search(self, query: str, k: int = 5, doc_id: str | None = None, dedupe: bool = False) -> list[dict]:
        """dedupe=True: из абзацев с одинаковым текстом в выдачу попадает только первый,
        чтобы дубликаты не занимали все k мест."""
        scores = self.scores(query)
        if doc_id is not None:
            scores = np.where(self.doc_index == doc_id, scores, -np.inf)
        # stable sort → при равных score порядок детерминирован (по порядку абзацев)
        order = np.argsort(-scores, kind="stable")
        hits, seen = [], set()
        for i in order:
            if len(hits) == k or not np.isfinite(scores[i]):
                break
            sha = self.paragraphs[i].get("sha1")
            if dedupe and sha in seen:
                continue
            seen.add(sha)
            hits.append({"pid": self.paragraphs[i]["pid"], "score": float(scores[i]), "rank": len(hits) + 1})
        return hits

    def rank_of(self, query: str, pid: str, doc_id: str | None = None) -> int:
        """Позиция абзаца pid в полном ранжировании (для анализа ошибок retrieval)."""
        for hit in self.search(query, k=len(self.paragraphs), doc_id=doc_id):
            if hit["pid"] == pid:
                return hit["rank"]
        return -1

DOC_REF_RE = re.compile(r"(?<![\w])([A-Za-zА-Яа-я]{1,4}\d+)(?=[_\-\s,.?!:;»\)]|$)")


def infer_doc_id(question: str, doc_ids: set[str]) -> str | None:
    """В вопросах нет doc_id, но документ часто назван в тексте: «записи D24_P12», «подразделения D13».
    Берём первый упомянутый код, совпадающий с существующим doc_id."""
    for m in DOC_REF_RE.finditer(question):
        if m.group(1) in doc_ids:
            return m.group(1)
        up = m.group(1).upper()
        if up in doc_ids:
            return up
    return None

# ------------------------------------------------------------------------ CLI

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--docs", required=True)
    ap.add_argument("--questions", required=True)
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--k1", type=float, default=1.5)
    ap.add_argument("--b", type=float, default=0.75)
    ap.add_argument("--stem-prefix", type=int, default=0, help="0 = без стемминга; 5–6 обычно помогает для русского")
    ap.add_argument("--max-chars", type=int, default=1500)
    ap.add_argument("--min-chars", type=int, default=40)
    ap.add_argument("--plain-tokens", action="store_true",
                    help="абляция: обычная токенизация razdel без сохранения кодов (D12-104 → d, 12-104)")
    ap.add_argument("--dedupe", action="store_true", help="не выдавать дубликаты абзацев (одинаковый текст)")
    ap.add_argument("--no-restrict-to-doc", dest="restrict_to_doc", action="store_false",
                    help="искать по всему корпусу, даже если документ вопроса известен")
    ap.add_argument("--restrict-to-doc", dest="restrict_to_doc", action="store_true",
                    help="(по умолчанию) если документ вопроса известен — искать только в нём")
    ap.set_defaults(restrict_to_doc=True)
    args = ap.parse_args()

    out = Path(args.out)
    docs = [normalize_document(r, i) for i, r in enumerate(read_jsonl(args.docs))]
    questions = [normalize_question(r, i) for i, r in enumerate(read_jsonl(args.questions))]
    paragraphs = segment_documents(docs, args.max_chars, args.min_chars)
    by_pid = {p["pid"]: p for p in paragraphs}
    write_jsonl(out / "paragraphs.jsonl", paragraphs)
    n_unique = len({p["sha1"] for p in paragraphs})
    print(f"Документов: {len(docs)}, абзацев: {len(paragraphs)} (уникальных по тексту: {n_unique}), "
          f"вопросов: {len(questions)}")

    doc_ids = {d["doc_id"] for d in docs}
    n_inferred = 0
    for q in questions:
        q["doc_id_source"] = "given" if q["doc_id"] else None
        if q["doc_id"] is None:
            q["doc_id"] = infer_doc_id(q["question"], doc_ids)
            if q["doc_id"]:
                q["doc_id_source"] = "question_text"
                n_inferred += 1
    if n_inferred:
        print(f"doc_id определён по тексту вопроса для {n_inferred} из {len(questions)} вопросов")
    n_gold = sum(q["has_gold"] for q in questions)
    print(f"Вопросов с разметкой: {n_gold}, без разметки (test): {len(questions) - n_gold}")

    n_warn = 0
    for q in questions:
        q["gold_pids"], warns = map_gold_evidence(q, paragraphs, by_pid)
        if warns:
            n_warn += 1
            print(f"  [!] {q['qid']}: " + "; ".join(warns))
        q["gold_groups"] = gold_groups(q["gold_pids"], paragraphs)
        if q["has_gold"] and q["answerable"] and not q["gold_pids"]:
            print(f"  [!] {q['qid']}: answerable, но нет золотых абзацев — исключён из recall")
    write_jsonl(out / "questions_prepared.jsonl", questions)

    retriever = BM25Retriever(paragraphs, args.k1, args.b, args.stem_prefix, keep_codes=not args.plain_tokens)
    n_restr = sum(bool(q["doc_id"]) for q in questions) if args.restrict_to_doc else 0
    print(f"Поиск в пределах документа вопроса: {n_restr} из {len(questions)} вопросов"
          + ("" if args.restrict_to_doc else " (фильтр выключен: --no-restrict-to-doc)"))
    rows = []
    for q in questions:
        hits = retriever.search(q["question"], args.k, q["doc_id"] if args.restrict_to_doc else None, args.dedupe)
        rows.append({"qid": q["qid"], "question": q["question"], "hits": hits,
                     "retrieved_pids": [h["pid"] for h in hits]})
    write_jsonl(out / "retrieval.jsonl", rows)

    from evaluate import retrieval_metrics  # метрики живут в evaluate.py (участник 3)
    m = retrieval_metrics(questions, rows, args.k)
    if not m.get("n"):
        print("\nНет вопросов с золотыми абзацами — recall не считается (test-выборка).")
        return
    print(f"\nRetrieval (BM25, top-{args.k}) по {m['n']} вопросам с доказательствами:")
    for key, val in m.items():
        if key != "n":
            print(f"  {key}: {val:.3f}")


if __name__ == "__main__":
    main()
