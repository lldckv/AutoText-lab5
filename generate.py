"""Участник 2: промпт, вызов LLM, разбор и валидация ответов.

Два режима, один и тот же промпт (prompts/answer_prompt.txt):
    rag  — контекст = top-k абзацев BM25 (из outputs/retrieval.jsonl);
    full — контекст = все абзацы документа вопроса (doc_id); если у вопроса нет doc_id,
           подаётся весь корпус (подходит только для небольших корпусов).

LLM — любой OpenAI-совместимый endpoint /chat/completions (OpenAI, Ollama, vLLM, LM Studio,
OpenRouter и т.п.). Настройка через переменные окружения:
    LLM_BASE_URL  (по умолчанию http://localhost:11434/v1 — Ollama)
    LLM_API_KEY   (для Ollama можно любой)
    LLM_MODEL     (например qwen2.5:7b-instruct или gpt-4o-mini)

Запуск:
    python generate.py --mode rag  --out outputs
    python generate.py --mode full --out outputs
    python generate.py --mode both --out outputs --backend mock   # проверка пайплайна без LLM
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Optional

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, ValidationError, ValidationInfo, field_validator, model_validator

from common import append_jsonl, approx_tokens, read_jsonl, tokenize

# ------------------------------------------------------------ схема ответа

class LLMAnswer(BaseModel):
    """Ответ LLM. Проверка того, что evidence_ids существуют в контексте, выполняется здесь же:
    допустимые id передаются через context={"allowed_ids": {...}} при model_validate."""
    model_config = ConfigDict(extra="ignore")

    answerable: bool
    answer: Optional[str] = None
    evidence_ids: list[str] = Field(default_factory=list)

    @field_validator("answer", mode="before")
    @classmethod
    def _answer_to_str(cls, v):
        # модели часто отвечают числом ("answer": 64); pydantic v2 не приводит int к str сам
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return str(v)
        return v

    @field_validator("evidence_ids", mode="before")
    @classmethod
    def _clean_ids(cls, v):
        if v is None:
            return []
        if isinstance(v, str):
            v = [v]
        cleaned = [str(x).strip().strip("[]").strip() for x in v]
        return list(dict.fromkeys(x for x in cleaned if x))  # без дублей, порядок сохраняется

    @model_validator(mode="after")
    def _check(self, info: ValidationInfo):
        if self.answerable:
            if not self.answer or not self.answer.strip():
                raise ValueError("answerable=true, но answer пустой")
            if not self.evidence_ids:
                raise ValueError("answerable=true, но evidence_ids пуст — доказательства обязательны")
        else:
            # отказ: ответ и доказательства не нужны
            self.answer = None
            self.evidence_ids = []
        allowed = (info.context or {}).get("allowed_ids")
        if allowed is not None:
            unknown = [i for i in self.evidence_ids if i not in allowed]
            if unknown:
                raise ValueError(f"evidence_ids отсутствуют в переданном контексте: {unknown}")
        return self


def extract_json(text: str) -> dict:
    """Достаёт первый JSON-объект из ответа (терпимо к ```json ...``` и тексту вокруг)."""
    text = re.sub(r"```(?:json)?", "", text).strip()
    start = text.find("{")
    if start < 0:
        raise ValueError("в ответе нет JSON-объекта")
    obj, _ = json.JSONDecoder().raw_decode(text[start:])
    if not isinstance(obj, dict):
        raise ValueError("JSON не является объектом")
    return obj


def parse_answer(raw: str, allowed_ids: set[str]) -> tuple[Optional[LLMAnswer], Optional[str], str]:
    """→ (ответ или None, текст ошибки или None, тип ошибки: ok|json_error|schema_error|unknown_ids)."""
    try:
        data = extract_json(raw)
    except (ValueError, json.JSONDecodeError) as e:
        return None, str(e), "json_error"
    try:
        return LLMAnswer.model_validate(data, context={"allowed_ids": allowed_ids}), None, "ok"
    except ValidationError as e:
        msg = "; ".join(err["msg"] for err in e.errors())
        kind = "unknown_ids" if "отсутствуют в переданном контексте" in msg else "schema_error"
        return None, msg, kind

# ------------------------------------------------------------------- промпт

def load_prompt(path: str | Path) -> str:
    tpl = Path(path).read_text(encoding="utf-8")
    assert "{context}" in tpl and "{question}" in tpl, "в промпте нужны {context} и {question}"
    return tpl


def format_context(paragraphs: list[dict]) -> str:
    return "\n\n".join(f"[{p['pid']}] {p['text']}" for p in paragraphs)


def build_prompt(template: str, question: str, paragraphs: list[dict]) -> str:
    # .replace, а не .format: в шаблоне есть фигурные скобки JSON-схемы
    return (template.replace("{context}", format_context(paragraphs))
            .replace("{allowed_ids}", ", ".join(p["pid"] for p in paragraphs))
            .replace("{question}", question))

# --------------------------------------------------------------------- LLM

class OpenAICompatibleLLM:
    def __init__(self, base_url: str, api_key: str, model: str, temperature: float = 0.0,
                 max_tokens: int = 400, json_mode: bool = True, timeout: int = 120):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.api_key, self.model = api_key, model
        self.temperature, self.max_tokens, self.json_mode, self.timeout = temperature, max_tokens, json_mode, timeout

    def chat(self, messages: list[dict]) -> dict:
        body = {"model": self.model, "messages": messages,
                "temperature": self.temperature, "max_tokens": self.max_tokens}
        if self.json_mode:
            body["response_format"] = {"type": "json_object"}
        req = urllib.request.Request(self.url, data=json.dumps(body).encode("utf-8"), method="POST",
                                     headers={"Content-Type": "application/json",
                                              "Authorization": f"Bearer {self.api_key}"})
        for attempt in range(4):  # повтор при 429/5xx
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                break
            except urllib.error.HTTPError as e:
                if e.code in (429, 500, 502, 503) and attempt < 3:
                    time.sleep(2 ** attempt)
                    continue
                raise RuntimeError(f"LLM HTTP {e.code}: {e.read().decode('utf-8', 'ignore')[:300]}") from e
        text = data["choices"][0]["message"]["content"] or ""
        usage = data.get("usage") or {}
        prompt_text = "\n".join(m["content"] for m in messages)
        return {
            "text": text,
            "prompt_tokens": usage.get("prompt_tokens", approx_tokens(prompt_text)),
            "completion_tokens": usage.get("completion_tokens", approx_tokens(text)),
            "tokens_estimated": not usage,
        }


class MockLLM:
    """Детерминированная заглушка для проверки пайплайна без LLM (НЕ для отчёта).
    Выбирает абзац с наибольшим пересечением слов с вопросом; при слабом пересечении — отказ."""
    model = "mock"

    def chat(self, messages: list[dict]) -> dict:
        prompt = messages[-1]["content"]
        question = prompt.rsplit("ВОПРОС:", 1)[-1].split("JSON:")[0].strip()
        ctx = prompt.split("КОНТЕКСТ:", 1)[-1].rsplit("ВОПРОС:", 1)[0].split("ДОПУСТИМЫЕ", 1)[0]
        paras = re.findall(r"\[([^\]\s]+)\] (.+)", ctx)
        qt = set(tokenize(question, stem_prefix=5))
        best, best_ov = None, 0.0
        for pid, text in paras:
            ov = len(qt & set(tokenize(text, stem_prefix=5))) / max(1, len(qt))
            if ov > best_ov:
                best, best_ov = (pid, text), ov
        if best is None or best_ov < 0.5:
            out = {"answerable": False, "answer": None, "evidence_ids": []}
        else:
            out = {"answerable": True, "answer": best[1].split(". ")[0], "evidence_ids": [best[0]]}
        text = json.dumps(out, ensure_ascii=False)
        return {"text": text, "prompt_tokens": approx_tokens(prompt),
                "completion_tokens": approx_tokens(text), "tokens_estimated": True}

# ------------------------------------------------------------------ режимы

def build_contexts(mode: str, questions: list[dict], paragraphs: list[dict], retrieval: dict) -> dict[str, list[dict]]:
    by_pid = {p["pid"]: p for p in paragraphs}
    by_doc: dict[str, list[dict]] = {}
    for p in paragraphs:
        by_doc.setdefault(p["doc_id"], []).append(p)
    ctx = {}
    for q in questions:
        top = retrieval[q["qid"]]["retrieved_pids"]
        if mode == "rag":
            ctx[q["qid"]] = [by_pid[pid] for pid in top]
        elif mode == "full":
            # документ вопроса: из данных/текста вопроса; иначе — документ top-1 абзаца BM25
            doc = q["doc_id"] if q["doc_id"] in by_doc else (by_pid[top[0]]["doc_id"] if top else None)
            ctx[q["qid"]] = by_doc.get(doc, paragraphs)
        else:
            raise ValueError(mode)
    return ctx


def run_mode(mode: str, llm, template: str, questions: list[dict], contexts: dict, out_path: Path,
             retries: int = 1, resume: bool = False) -> list[dict]:
    done = {}
    if resume and out_path.exists():
        done = {r["qid"]: r for r in read_jsonl(out_path)}
    elif out_path.exists():
        out_path.unlink()
    rows = list(done.values())
    for n, q in enumerate(questions, 1):
        if q["qid"] in done:
            continue
        ctx = contexts[q["qid"]]
        allowed = {p["pid"] for p in ctx}
        messages = [{"role": "user", "content": build_prompt(template, q["question"], ctx)}]
        t0 = time.perf_counter()
        pt = ct = 0
        estimated = False
        raw, parsed, err, kind, attempts = "", None, None, "ok", 0
        attempt_errors = []  # ошибки неудачных попыток — чтобы понять, почему понадобился повтор
        for attempts in range(1, retries + 2):
            try:
                resp = llm.chat(messages)
            except Exception as e:  # сетевые ошибки фиксируем, не роняя прогон
                raw, err, kind = "", str(e), "llm_error"
                break
            pt += resp["prompt_tokens"]
            ct += resp["completion_tokens"]
            estimated = estimated or resp["tokens_estimated"]
            raw = resp["text"]
            parsed, err, kind = parse_answer(raw, allowed)
            if parsed is not None:
                break
            attempt_errors.append({"kind": kind, "error": err, "raw": raw[:300]})
            # одна попытка исправления: сообщаем модели об ошибке
            messages = messages + [{"role": "assistant", "content": raw},
                                   {"role": "user", "content": f"Ответ не прошёл проверку: {err}. "
                                    "Верни исправленный JSON строго по схеме. В evidence_ids допустимы только: "
                                    + ", ".join(sorted(allowed))}]
        latency = time.perf_counter() - t0
        row = {
            "qid": q["qid"], "mode": mode, "model": getattr(llm, "model", "?"),
            "question": q["question"], "has_gold": q.get("has_gold", True), "doc_id": q.get("doc_id"),
            "gold_answerable": q["answerable"], "gold_answers": q["gold_answers"],
            "gold_pids": q.get("gold_pids", []), "context_pids": [p["pid"] for p in ctx],
            "gold_in_context": bool(set(q.get("gold_pids", [])) & allowed),
            "gold_groups": q.get("gold_groups", []),
            # с учётом дубликатов: в контексте есть абзац с тем же текстом, что и золотой
            "gold_in_context_text": any(set(g) & allowed for g in q.get("gold_groups", [])),
            "raw_response": raw, "valid": parsed is not None, "error_type": kind, "error": err,
            "pred_answerable": parsed.answerable if parsed else None,
            "pred_answer": parsed.answer if parsed else None,
            "pred_evidence_ids": parsed.evidence_ids if parsed else [],
            "latency_s": round(latency, 4), "prompt_tokens": pt, "completion_tokens": ct,
            "total_tokens": pt + ct, "tokens_estimated": estimated, "attempts": attempts,
            "attempt_errors": attempt_errors,
        }
        append_jsonl(out_path, row)
        rows.append(row)
        status = "OK " if row["valid"] else kind
        print(f"[{mode}] {n}/{len(questions)} {q['qid']} {status} {latency:.2f}s {pt + ct} tok")
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["rag", "full", "both"], default="both")
    ap.add_argument("--out", default="outputs", help="папка с результатами retrieve.py")
    ap.add_argument("--prompt", default="prompts/answer_prompt.txt")
    ap.add_argument("--backend", choices=["openai", "mock"], default="openai")
    ap.add_argument("--model", default=os.getenv("LLM_MODEL", "qwen2.5:7b-instruct"))
    ap.add_argument("--base-url", default=os.getenv("LLM_BASE_URL", "http://localhost:11434/v1"))
    ap.add_argument("--no-json-mode", action="store_true", help="если endpoint не поддерживает response_format")
    ap.add_argument("--max-tokens", type=int, default=400)
    ap.add_argument("--retries", type=int, default=1, help="число повторных попыток при невалидном JSON")
    ap.add_argument("--limit", type=int, default=0, help="обработать только первые N вопросов")
    ap.add_argument("--resume", action="store_true", help="дописать к существующим результатам")
    args = ap.parse_args()

    out = Path(args.out)
    for name in ("questions_prepared.jsonl", "paragraphs.jsonl", "retrieval.jsonl"):
        if not (out / name).exists():
            raise SystemExit(f"Нет {out / name} — сначала запустите retrieve.py с --out {out}")
    questions = read_jsonl(out / "questions_prepared.jsonl")
    if args.limit:
        questions = questions[:args.limit]
    paragraphs = read_jsonl(out / "paragraphs.jsonl")
    retrieval = {r["qid"]: r for r in read_jsonl(out / "retrieval.jsonl")}
    template = load_prompt(args.prompt)

    if args.backend == "mock":
        llm = MockLLM()
    else:
        llm = OpenAICompatibleLLM(args.base_url, os.getenv("LLM_API_KEY", "ollama"), args.model,
                                  max_tokens=args.max_tokens, json_mode=not args.no_json_mode)

    modes = ["rag", "full"] if args.mode == "both" else [args.mode]
    all_rows = []
    for mode in modes:
        if mode == "full":
            n_none = sum(not q["doc_id"] for q in questions)
            if n_none:
                print(f"[full] для {n_none} вопросов документ не назван — берётся документ top-1 абзаца BM25")
        contexts = build_contexts(mode, questions, paragraphs, retrieval)
        all_rows += run_mode(mode, llm, template, questions, contexts, out / f"results_{mode}.jsonl",
                             args.retries, args.resume)

    # сводный CSV по всем режимам, которые уже есть на диске
    frames = [pd.DataFrame(read_jsonl(p)) for p in sorted(out.glob("results_*.jsonl"))]
    if frames:
        pd.concat(frames).to_csv(out / "results_all.csv", index=False, encoding="utf-8")
        print(f"\nСохранено: {out / 'results_all.csv'}")


if __name__ == "__main__":
    main()
