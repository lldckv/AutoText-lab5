"""Участник 3: метрики, сравнение режимов, отбор ошибок, отчёт.

Запуск:
    python evaluate.py retrieval --out outputs   # recall@k до подключения LLM
    python evaluate.py all       --out outputs   # всё: метрики режимов, ошибки, отчёт

Создаёт:
    outputs/comparison.csv       — таблица метрик rag vs full
    outputs/error_analysis.csv   — 15 ошибок (3 категории × 5) с полями для ручного разбора
    outputs/report.md            — отчёт (цифры заполняются автоматически, выводы — вручную)
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from common import normalize_text, read_jsonl, tokenize

# ------------------------------------------------------------- retrieval

def retrieval_metrics(questions: list[dict], retrieval_rows: list[dict], k: int = 5) -> dict:
    """Recall@k доказательных абзацев по вопросам, у которых есть золотые абзацы.
    recall@k  — средняя доля золотых абзацев, попавших в top-k (macro);
    hit@k     — доля вопросов, где найден хотя бы один золотой абзац;
    all@k     — доля вопросов, где найдены все золотые абзацы;
    mrr@k     — средний 1/rank первого золотого абзаца;
    recall_text@k — как recall@k, но золотой абзац считается найденным, если найден любой абзац
                    с идентичным текстом (в корпусе есть дубликаты)."""
    ret = {r["qid"]: r["retrieved_pids"][:k] for r in retrieval_rows}
    rec, hit, full, rr, rec_t = [], [], [], [], []
    for q in questions:
        gold = set(q.get("gold_pids", []))
        if not gold or q["qid"] not in ret:
            continue
        got = ret[q["qid"]]
        found = gold & set(got)
        rec.append(len(found) / len(gold))
        hit.append(bool(found))
        full.append(found == gold)
        rank = next((i + 1 for i, pid in enumerate(got) if pid in gold), None)
        rr.append(1 / rank if rank else 0.0)
        groups = q.get("gold_groups") or [[g] for g in gold]
        rec_t.append(np.mean([bool(set(grp) & set(got)) for grp in groups]))
    if not rec:
        return {"n": 0}
    return {"n": len(rec), f"recall@{k}": float(np.mean(rec)), f"hit@{k}": float(np.mean(hit)),
            f"all@{k}": float(np.mean(full)), f"mrr@{k}": float(np.mean(rr)),
            f"recall_text@{k}": float(np.mean(rec_t))}

# --------------------------------------------------------------- ответы

def token_f1(pred: str, gold: str) -> float:
    p, g = normalize_text(pred).split(), normalize_text(gold).split()
    if not p or not g:
        return float(p == g)
    common = Counter(p) & Counter(g)
    same = sum(common.values())
    if same == 0:
        return 0.0
    prec, rec = same / len(p), same / len(g)
    return 2 * prec * rec / (prec + rec)


def answer_scores(pred: str | None, golds: list[str]) -> dict:
    if not pred or not golds:
        return {"em": 0.0, "f1": 0.0, "contains": 0.0}
    np_ = normalize_text(pred)
    return {
        "em": max(float(np_ == normalize_text(g)) for g in golds),
        "f1": max(token_f1(pred, g) for g in golds),
        # золотой ответ целиком содержится в предсказании (LLM часто отвечает длиннее)
        "contains": max(float(normalize_text(g) in np_) for g in golds if normalize_text(g)) if any(normalize_text(g) for g in golds) else 0.0,
    }


def evidence_scores(pred: list[str], gold: list[str]) -> dict:
    p, g = set(pred), set(gold)
    if not g:
        return {"ev_p": np.nan, "ev_r": np.nan, "ev_f1": np.nan, "ev_hit": np.nan}
    inter = len(p & g)
    prec = inter / len(p) if p else 0.0
    rec = inter / len(g)
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"ev_p": prec, "ev_r": rec, "ev_f1": f1, "ev_hit": float(inter > 0)}


def score_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Добавляет к результатам одного прогона построчные метрики."""
    df = df.copy()
    df["pred_answerable_f"] = df["pred_answerable"].fillna(False).astype(bool)  # невалидный ответ = отказ
    a = df.apply(lambda r: answer_scores(r["pred_answer"], r["gold_answers"]) if r["pred_answerable_f"] else
                 {"em": 0.0, "f1": 0.0, "contains": 0.0}, axis=1, result_type="expand")
    e = df.apply(lambda r: evidence_scores(r["pred_evidence_ids"], r["gold_pids"]), axis=1, result_type="expand")
    # evidence_hit с учётом дубликатов: модель сослалась на абзац с тем же текстом, что и золотой
    e["ev_hit_text"] = df.apply(lambda r: float(any(set(g) & set(r["pred_evidence_ids"]) for g in (r.get("gold_groups") or [])))
                                if r.get("gold_groups") else np.nan, axis=1)
    df = pd.concat([df, a, e], axis=1)
    df["answer_correct"] = (df["f1"] >= 0.5) | (df["contains"] == 1.0)
    return df


def mode_metrics(df_all: pd.DataFrame) -> dict:
    """Качество — только по вопросам с разметкой; время, токены, валидность — по всем."""
    df = df_all[df_all["has_gold"]] if "has_gold" in df_all else df_all
    ga = df["gold_answerable"].astype(bool)
    pa = df["pred_answerable_f"]
    ans = df[ga]
    both = df[ga & pa]
    unans = df[~ga]
    tp_ref = int(((~ga) & (~pa)).sum())  # правильный отказ
    fp_ref = int((ga & ~pa).sum())       # ложный отказ
    fn_ref = int(((~ga) & pa).sum())     # галлюцинированный ответ на неотвечаемый вопрос
    prec_ref = tp_ref / (tp_ref + fp_ref) if tp_ref + fp_ref else np.nan
    rec_ref = tp_ref / (tp_ref + fn_ref) if tp_ref + fn_ref else np.nan
    m = {
        "n_questions": len(df_all),
        "n_with_gold": len(df),
        "valid_json_rate": df_all["valid"].mean(),
        "retry_rate": (df_all["attempts"] > 1).mean(),
        "invalid_evidence_id_rate": (df_all["error_type"] == "unknown_ids").mean(),
        # ответы
        "EM (answerable, отказ=0)": ans["em"].mean(),
        "F1 (answerable, отказ=0)": ans["f1"].mean(),
        "answer_accuracy (answerable)": ans["answer_correct"].mean(),
        "F1 (когда модель ответила)": both["f1"].mean(),
        # доказательства
        "evidence_precision": both["ev_p"].mean(),
        "evidence_recall": both["ev_r"].mean(),
        "evidence_f1": both["ev_f1"].mean(),
        "evidence_hit": both["ev_hit"].mean(),
        "evidence_hit_text (с учётом дубликатов)": both["ev_hit_text"].mean(),
        "gold_in_context_rate": ans["gold_in_context"].mean(),
        "gold_in_context_text_rate": ans["gold_in_context_text"].mean() if "gold_in_context_text" in ans else np.nan,
        # отказы / answerable
        "answerable_accuracy": (ga == pa).mean(),
        "refusal_rate": (~df_all["pred_answerable_f"]).mean(),
        "false_refusal_rate (среди answerable)": (~ans["pred_answerable_f"]).mean() if len(ans) else np.nan,
        "false_answer_rate (среди unanswerable)": unans["pred_answerable_f"].mean() if len(unans) else np.nan,
        "refusal_precision": prec_ref,
        "refusal_recall": rec_ref,
        # время и токены
        "latency_mean_s": df_all["latency_s"].mean(),
        "latency_median_s": df_all["latency_s"].median(),
        "latency_p95_s": df_all["latency_s"].quantile(0.95),
        "prompt_tokens_mean": df_all["prompt_tokens"].mean(),
        "completion_tokens_mean": df_all["completion_tokens"].mean(),
        "total_tokens_sum": df_all["total_tokens"].sum(),
        "tokens_estimated": bool(df_all["tokens_estimated"].any()),
    }
    return m

# --------------------------------------------------------- анализ ошибок

def select_errors(scored: dict[str, pd.DataFrame], questions: dict, paragraphs: dict,
                  retrieval: dict, n: int = 5) -> pd.DataFrame:
    """3 категории по n ошибок. Отбор детерминированный (сортировка по qid)."""
    from retrieve import BM25Retriever  # для ранга золотого абзаца в полном ранжировании
    retriever = BM25Retriever(list(paragraphs.values()))
    rows = []
    scored = {m: (d[d["has_gold"]] if "has_gold" in d else d) for m, d in scored.items()}
    questions = {k: q for k, q in questions.items() if q.get("has_gold", True)}

    def snippet(pid, size=200):
        return paragraphs[pid]["text"][:size] if pid in paragraphs else ""

    # 1. retrieval: золотой абзац не попал в top-k
    rag = scored.get("rag")
    cands = []
    for qid, q in sorted(questions.items()):
        gold = q.get("gold_pids", [])
        if not gold or qid not in retrieval:
            continue
        got = retrieval[qid]["retrieved_pids"]
        missing = [g for g in gold if g not in got]
        if not missing:
            continue
        g = missing[0]
        qt = set(tokenize(q["question"]))
        gt = set(tokenize(paragraphs[g]["text"]))
        ranks = [retriever.rank_of(q["question"], m) for m in missing]
        cands.append({
            "category": "1_retrieval", "subtype": "gold не в top-k" if len(missing) == len(gold) else "найдена часть gold",
            "qid": qid, "mode": "rag", "question": q["question"], "gold_answer": "; ".join(q["gold_answers"]),
            "pred_answer": _pred(rag, qid, "pred_answer"), "gold_pids": gold, "context_pids": got,
            "pred_evidence_ids": _pred(rag, qid, "pred_evidence_ids"),
            "gold_rank": ranks, "gold_text": snippet(g), "top1_text": snippet(got[0]) if got else "",
            "auto_hint": f"слова вопроса без совпадения в gold: {sorted(qt - gt)[:10]}; общие: {sorted(qt & gt)[:10]}",
        })
    rows += cands[:n]

    # 2. LLM: правильный абзац в контексте, но ответ/доказательства неверны
    cands = []
    for mode in ("rag", "full"):
        df = scored.get(mode)
        if df is None:
            continue
        sub = df[df["gold_answerable"] & df["gold_in_context"]].sort_values("qid")
        for _, r in sub.iterrows():
            reasons = []
            if not r["valid"]:
                reasons.append(f"невалидный ответ ({r['error_type']}): {r['error']}")
            elif not r["pred_answerable_f"]:
                reasons.append("ложный отказ при наличии gold в контексте")
            else:
                if not r["answer_correct"]:
                    reasons.append(f"неверный ответ (F1={r['f1']:.2f})")
                if r["ev_hit"] == 0:
                    reasons.append("evidence не содержит gold-абзаца")
                elif r["ev_p"] < 1:
                    reasons.append("в evidence есть лишние абзацы")
            if reasons:
                cands.append(_err_row("2_llm_gold_in_context", "; ".join(reasons), r, paragraphs))
    # сначала уникальные вопросы, затем повторы из другого режима
    seen, uniq, rest = set(), [], []
    for c in cands:
        (rest if c["qid"] in seen else uniq).append(c)
        seen.add(c["qid"])
    # «лишние абзацы» — самая мягкая ошибка, ставим в конец
    uniq.sort(key=lambda c: c["subtype"] == "в evidence есть лишние абзацы")
    rows += (uniq + rest)[:n]
    used = {r["qid"] for r in rows}

    # 3. answerable: несовпадение предсказанной и золотой отвечаемости
    cands = []
    for mode in ("rag", "full"):
        df = scored.get(mode)
        if df is None:
            continue
        sub = df[df["gold_answerable"] != df["pred_answerable_f"]].sort_values("qid")
        for _, r in sub.iterrows():
            if r["gold_answerable"]:
                st = "ложный отказ (gold в контексте)" if r["gold_in_context"] else \
                     "отказ при отсутствии gold в контексте (корректно относительно контекста)"
            else:
                st = "ответ на неотвечаемый вопрос (галлюцинация)"
            cands.append(_err_row("3_answerability", st, r, paragraphs))
    # приоритет: галлюцинации, затем ложные отказы, затем «корректные относительно контекста»
    prio = {"ответ на неотвечаемый вопрос (галлюцинация)": 0, "ложный отказ (gold в контексте)": 1}
    # один вопрос — один раз; вопросы, уже разобранные в категориях 1–2, — в последнюю очередь
    best = {}
    for c in sorted(cands, key=lambda c: (prio.get(c["subtype"], 2), c["qid"])):
        best.setdefault(c["qid"], c)
    cands = sorted(best.values(), key=lambda c: (c["qid"] in used, prio.get(c["subtype"], 2), c["qid"]))
    rows += cands[:n]

    df = pd.DataFrame(rows)
    if not df.empty:
        df["cause_manual"] = ""   # заполнить вручную: причина ошибки
        df["fix_idea"] = ""       # заполнить вручную: как исправить
    return df


def _show(v, empty="—"):
    if v is None or (isinstance(v, float) and np.isnan(v)) or v == "":
        return empty
    return v


def _pred(df, qid, col):
    if df is None:
        return None
    s = df[df["qid"] == qid]
    return s.iloc[0][col] if len(s) else None


def _err_row(cat, subtype, r, paragraphs):
    gold = r["gold_pids"]
    return {
        "category": cat, "subtype": subtype, "qid": r["qid"], "mode": r["mode"], "question": r["question"],
        "gold_answer": "; ".join(r["gold_answers"]), "pred_answer": r["pred_answer"],
        "gold_pids": gold, "context_pids": r["context_pids"], "pred_evidence_ids": r["pred_evidence_ids"],
        "gold_rank": None, "gold_text": paragraphs[gold[0]]["text"][:200] if gold and gold[0] in paragraphs else "",
        "top1_text": "", "auto_hint": (r["raw_response"] or "")[:200],
    }

# ----------------------------------------------------------------- отчёт

def md_table(df: pd.DataFrame) -> str:
    def fmt(v):
        if isinstance(v, (float, np.floating)):
            return "—" if np.isnan(v) else f"{v:.3f}"
        return str(v)
    cols = [df.index.name or ""] + list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for idx, row in df.iterrows():
        lines.append("| " + " | ".join([str(idx)] + [fmt(v) for v in row]) + " |")
    return "\n".join(lines)


def write_report(path: Path, stats: dict, ret_m: dict, comp: pd.DataFrame, errors: pd.DataFrame) -> None:
    L = ["# Отчёт: BM25 + LLM для ответов на вопросы по документам", "",
         "## 1. Данные", "",
         f"- документов: {stats['docs']}, абзацев: {stats['paragraphs']} "
         f"(в среднем {stats['avg_len']:.0f} символов на абзац)",
         f"- вопросов: {stats['questions']}, с разметкой: {stats['with_gold']}, из них answerable: "
         f"{stats['answerable']}, unanswerable: {stats['with_gold'] - stats['answerable']}", "",
         "## 2. Архитектура", "",
         "1. `retrieve.py` — абзацы по пустым строкам (короткие заголовки приклеиваются к следующему абзацу, "
         "длинные режутся по предложениям `razdel.sentenize`); id = `{doc_id}_p{NNN}`, зависит только от "
         "документа и позиции абзаца в нём. Токенизация `razdel`, нижний регистр, ё→е, стоп-слова; `BM25Okapi`.",
         "2. `generate.py` — один промпт (`prompts/answer_prompt.txt`) для обоих режимов: "
         "**rag** — top-5 BM25, **full** — все абзацы документа. Ответ → JSON → `pydantic.LLMAnswer`; "
         "проверяется согласованность полей и что все `evidence_ids` есть в переданном контексте; "
         "при ошибке — одна повторная попытка с текстом ошибки.",
         "3. `evaluate.py` — метрики, сравнение, отбор ошибок, этот отчёт.", "",
         "## 3. Retrieval до подключения LLM", "",
         md_table(pd.DataFrame({"BM25": ret_m}).rename_axis("метрика")), "",
         "## 4. Сравнение режимов", "",
         md_table(comp), "",
         "> Если `tokens_estimated = True`, API не вернул usage и токены оценены по длине текста.", "",
         "**Выводы (заполнить):** TODO — где выше качество ответов и доказательств, как отличается "
         "доля отказов, во сколько раз отличаются токены и время.", "",
         "## 5. Анализ ошибок", ""]
    titles = {"1_retrieval": "5.1 Ошибки retrieval (gold-абзац не попал в top-5)",
              "2_llm_gold_in_context": "5.2 Ошибки LLM при наличии правильного абзаца в контексте",
              "3_answerability": "5.3 Ошибки определения answerable"}
    for cat, title in titles.items():
        L += [f"### {title}", ""]
        sub = errors[errors["category"] == cat] if not errors.empty else errors
        if sub.empty:
            L += ["Ошибок этой категории не найдено.", ""]
            continue
        if len(sub) < 5:
            L += [f"Найдено только {len(sub)} ошибок этой категории.", ""]
        for i, (_, e) in enumerate(sub.iterrows(), 1):
            L += [f"**{i}. `{e['qid']}` ({e['mode']}) — {e['subtype']}**", "",
                  f"- Вопрос: {e['question']}",
                  f"- Золотой ответ: {_show(e['gold_answer'])}; ответ модели: {_show(e['pred_answer'], 'отказ / невалидный ответ')}",
                  f"- gold: {e['gold_pids']}; evidence модели: {e['pred_evidence_ids']}"]
            if e["category"] == "1_retrieval":
                L += [f"- ранг gold в полном BM25-ранжировании: {e['gold_rank']}", f"- подсказка: {e['auto_hint']}"]
            L += [f"- Gold-абзац: «{e['gold_text']}…»",
                  "- **Причина:** TODO", "- **Как исправить:** TODO", ""]
    L += ["## 6. Итоги и возможные улучшения", "", "TODO", ""]
    path.write_text("\n".join(L), encoding="utf-8")

# ------------------------------------------------------------------- CLI

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["retrieval", "all"], nargs="?", default="all")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--k", type=int, default=5)
    args = ap.parse_args()
    out = Path(args.out)

    questions = read_jsonl(out / "questions_prepared.jsonl")
    retrieval_rows = read_jsonl(out / "retrieval.jsonl")
    ret_m = retrieval_metrics(questions, retrieval_rows, args.k)
    print("Retrieval:", {k: round(v, 3) if isinstance(v, float) else v for k, v in ret_m.items()})
    if args.stage == "retrieval":
        return

    paragraphs = {p["pid"]: p for p in read_jsonl(out / "paragraphs.jsonl")}
    scored, comp = {}, {}
    for mode in ("rag", "full"):
        p = out / f"results_{mode}.jsonl"
        if p.exists():
            scored[mode] = score_rows(pd.DataFrame(read_jsonl(p)))
            comp[mode] = mode_metrics(scored[mode])
    if not scored:
        raise SystemExit("Нет results_*.jsonl — сначала запустите generate.py")
    comp_df = pd.DataFrame(comp).rename_axis("метрика")
    comp_df.to_csv(out / "comparison.csv", encoding="utf-8")
    with pd.option_context("display.width", 140, "display.max_rows", 100, "display.float_format", "{:.3f}".format):
        print(comp_df)
    pd.concat(scored.values()).to_csv(out / "results_scored.csv", index=False, encoding="utf-8")

    errors = select_errors(scored, {q["qid"]: q for q in questions}, paragraphs,
                           {r["qid"]: r for r in retrieval_rows})
    errors.to_csv(out / "error_analysis.csv", index=False, encoding="utf-8")
    print("\nОтобрано ошибок:", errors["category"].value_counts().to_dict() if not errors.empty else 0)

    stats = {"docs": len({p["doc_id"] for p in paragraphs.values()}), "paragraphs": len(paragraphs),
             "avg_len": np.mean([len(p["text"]) for p in paragraphs.values()]),
             "questions": len(questions), "answerable": sum(bool(q["answerable"]) for q in questions),
             "with_gold": sum(q.get("has_gold", True) for q in questions)}
    write_report(out / "report.md", stats, ret_m, comp_df, errors)
    print(f"Отчёт: {out / 'report.md'}")


if __name__ == "__main__":
    main()
