from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.rag import (
    AVAILABLE_GROQ_MODELS,
    answer_question,
    build_vector_store,
    create_chat_model,
)

EVALS_DIR = Path(__file__).resolve().parent
QUESTIONS_PATH = EVALS_DIR / "questions.json"
RESULTS_JSON_PATH = EVALS_DIR / "results.json"
REPORT_MD_PATH = EVALS_DIR / "EVAL_REPORT.md"

_REFUSAL_MARKERS = (
    "does not specify",
    "does not include",
    "does not contain",
    "not available",
    "not mentioned",
    "not provided",
    "not specified",
    "no information",
    "పేర్కొనబడలేదు",
    "అందుబాటులో లేదు",
    "వివరాలు లేవు",
    "సమాచారం లేదు",
    "లేదు",
    "లేవు",
)


def _normalize(text: str) -> str:
    return text.replace("\u202f", " ").replace("\u00a0", " ").replace("\u2011", "-").casefold()


def score_answer(item: dict[str, Any], answer_text: str) -> tuple[bool, float, list[str]]:
    """Return ``(exact_pass, fact_recall, missing_facts)``."""
    norm = _normalize(answer_text)
    if item.get("expect_refusal"):
        refused = any(marker in norm for marker in _REFUSAL_MARKERS)
        return refused, (1.0 if refused else 0.0), ([] if refused else ["expected refusal"])

    required = list(item.get("required_facts", []))
    alt_facts = list(item.get("alt_facts", []))
    missing: list[str] = []
    matched = 0
    for fact in required:
        fact_norm = _normalize(str(fact))
        if fact_norm in norm:
            matched += 1
        elif alt_facts and any(_normalize(str(a)) in norm for a in alt_facts):
            matched += 1
        else:
            missing.append(str(fact))

    recall = matched / len(required) if required else 1.0
    exact_pass = len(missing) == 0
    return exact_pass, recall, missing


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, math.ceil(p * len(ordered)) - 1))
    return ordered[index]


def run_benchmark(
    models: list[str],
    *,
    retrieval_strategy: str = "hybrid_rrf",
    retrieval_mode: str = "auto",
    lang_filter: str = "all",
    max_questions: int | None = None,
) -> dict[str, Any]:
    questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    if lang_filter in {"en", "te"}:
        questions = [q for q in questions if q.get("lang", "en") == lang_filter]
    if max_questions is not None:
        questions = questions[:max_questions]

    vector_store = build_vector_store()
    model_summaries: list[dict[str, Any]] = []

    for model_name in models:
        print(f"\n=== Evaluating {model_name} (strategy={retrieval_strategy}, mode={retrieval_mode}) ===")
        chat_model = create_chat_model(model_override=model_name)
        latencies: list[float] = []
        exact_passes = 0
        recalls: list[float] = []
        per_question: list[dict[str, Any]] = []

        for item in questions:
            t0 = time.perf_counter()
            error_msg: str | None = None
            mode_used = "error"
            answer_text = ""
            try:
                result = answer_question(
                    item["question"],
                    vector_store,
                    chat_model,
                    k=5,
                    retrieval_mode=retrieval_mode,
                    retrieval_strategy=retrieval_strategy,
                    response_style="concise",
                )
                answer_text = result.answer
                mode_used = result.mode_used
            except Exception as exc:
                error_msg = str(exc)

            elapsed = time.perf_counter() - t0
            latencies.append(elapsed)

            if error_msg:
                passed, recall, missing = False, 0.0, [f"ERROR: {error_msg}"]
            else:
                passed, recall, missing = score_answer(item, answer_text)

            exact_passes += int(passed)
            recalls.append(recall)
            status = "PASS" if passed else "FAIL"
            print(f"  [{item['id']}] {status:4s} | {elapsed:5.2f}s | {mode_used:7s} | {item['category']}" + (f" | missing={missing}" if missing else ""))

            per_question.append(
                {
                    "id": item["id"],
                    "lang": item.get("lang", "en"),
                    "category": item["category"],
                    "passed": passed,
                    "fact_recall": round(recall, 4),
                    "latency_sec": round(elapsed, 3),
                    "mode_used": mode_used,
                    "missing": missing,
                    "answer_preview": answer_text[:220],
                }
            )

        total = len(questions)
        en_items = [r for r in per_question if r["lang"] == "en"]
        te_items = [r for r in per_question if r["lang"] == "te"]
        summary = {
            "model": model_name,
            "retrieval_strategy": retrieval_strategy,
            "retrieval_mode": retrieval_mode,
            "total_questions": total,
            "exact_passes": exact_passes,
            "exact_match_pct": round((exact_passes / total) * 100, 1) if total else 0.0,
            "en_exact_match_pct": round((sum(r["passed"] for r in en_items) / len(en_items)) * 100, 1) if en_items else None,
            "te_exact_match_pct": round((sum(r["passed"] for r in te_items) / len(te_items)) * 100, 1) if te_items else None,
            "mean_fact_recall_pct": round(statistics.mean(recalls) * 100, 1) if recalls else 0.0,
            "mean_latency_sec": round(statistics.mean(latencies), 2) if latencies else 0.0,
            "p95_latency_sec": round(_percentile(latencies, 0.95), 2) if latencies else 0.0,
            "results": per_question,
        }
        model_summaries.append(summary)

    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "retrieval_strategy": retrieval_strategy,
        "retrieval_mode": retrieval_mode,
        "models": model_summaries,
    }
    RESULTS_JSON_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    _write_markdown_report(payload)
    return payload


def _write_markdown_report(payload: dict[str, Any]) -> None:
    lines = [
        "# SVEC College Assistant — Evaluation Benchmark Report",
        "",
        f"- **Run Timestamp (UTC):** `{payload['timestamp_utc']}`",
        f"- **Retrieval Strategy:** `{payload['retrieval_strategy']}`",
        f"- **Answer Mode:** `{payload['retrieval_mode']}`",
        "",
        "## Model Comparison Summary",
        "",
        "| Model | Overall Exact | EN Exact | TE Exact | Fact Recall | Mean Latency | P95 Latency | Passed / Total |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for m in payload["models"]:
        en_s = f"{m['en_exact_match_pct']}%" if m.get("en_exact_match_pct") is not None else "—"
        te_s = f"{m['te_exact_match_pct']}%" if m.get("te_exact_match_pct") is not None else "—"
        lines.append(
            f"| `{m['model']}` | **{m['exact_match_pct']}%** | {en_s} | {te_s} | "
            f"{m['mean_fact_recall_pct']}% | {m['mean_latency_sec']:.2f}s | {m['p95_latency_sec']:.2f}s | "
            f"{m['exact_passes']} / {m['total_questions']} |"
        )
    lines.append("")
    REPORT_MD_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark SVEC College Assistant across Groq models.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(AVAILABLE_GROQ_MODELS),
        help="Model IDs to evaluate.",
    )
    parser.add_argument(
        "--strategy",
        choices=("hybrid_rrf", "hybrid_dense", "tfidf"),
        default="hybrid_rrf",
    )
    parser.add_argument(
        "--mode",
        choices=("auto", "full", "rag"),
        default="auto",
    )
    parser.add_argument("--lang", choices=("all", "en", "te"), default="all", help="Filter benchmark questions by language.")
    parser.add_argument("--limit", type=int, default=None, help="Optional cap on number of questions.")
    args = parser.parse_args()

    payload = run_benchmark(
        args.models,
        retrieval_strategy=args.strategy,
        retrieval_mode=args.mode,
        lang_filter=args.lang,
        max_questions=args.limit,
    )
    print("\n=== SUMMARY ===")
    for m in payload["models"]:
        print(
            f"  {m['model']:22s} | exact={m['exact_match_pct']:5.1f}% "
            f"({m['exact_passes']}/{m['total_questions']}) | "
            f"mean={m['mean_latency_sec']:.2f}s | p95={m['p95_latency_sec']:.2f}s"
        )
    print(f"\nSaved: {RESULTS_JSON_PATH} and {REPORT_MD_PATH}")


if __name__ == "__main__":
    main()
