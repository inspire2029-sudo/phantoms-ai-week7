from __future__ import annotations

import csv
import json
import os
import statistics
import time
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv

load_dotenv()
ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "golden_dataset.json"
RESULTS = ROOT / "results"
API = os.getenv("EVALUATION_API", "http://127.0.0.1:8000/api/v1/answer")
CASES = json.loads(DATASET.read_text(encoding="utf-8"))


def call(question: str, top_k: int) -> tuple[dict[str, Any], float]:
    started = time.perf_counter()
    response = requests.post(
        API,
        json={"question": question},
        params={"top_k": top_k},
        timeout=240,
    )
    elapsed = time.perf_counter() - started
    response.raise_for_status()
    return response.json(), elapsed


def score_answer(answer: str | None, expected_terms: list[str]) -> float | None:
    if not expected_terms:
        return None
    text = (answer or "").casefold()
    hits = sum(term.casefold() in text for term in expected_terms)
    return hits / len(expected_terms)


def run() -> int:
    RESULTS.mkdir(exist_ok=True)
    rows = []
    for variant, top_k in (("baseline_top3", 3), ("improved_top5", 5)):
        print(f"\n[RUN] {variant}")
        for case in CASES:
            try:
                result, latency = call(case["question"], top_k)
                expected = case["expected_status"]
                actual = result.get("status", "error")
                correct_decision = actual == expected
                answer_score = score_answer(result.get("answer"), case["expected_terms"]) if expected == "answered" else None
                rows.append({
                    "variant": variant,
                    "id": case["id"],
                    "category": case["category"],
                    "expected_status": expected,
                    "reference_answer": case["reference_answer"],
                    "expected_terms": "; ".join(case["expected_terms"]),
                    "actual_status": actual,
                    "decision_correct": correct_decision,
                    "answer_term_coverage": answer_score,
                    "latency_seconds": round(latency, 3),
                    "answer": result.get("answer") or "",
                    "sources": json.dumps(result.get("sources", []), ensure_ascii=False),
                    "error": "",
                })
            except Exception as exc:
                rows.append({
                    "variant": variant, "id": case["id"], "category": case["category"],
                    "expected_status": case["expected_status"], "actual_status": "error",
                    "reference_answer": case["reference_answer"],
                    "expected_terms": "; ".join(case["expected_terms"]),
                    "decision_correct": False, "answer_term_coverage": None,
                    "latency_seconds": None, "answer": "", "sources": "[]",
                    "error": type(exc).__name__,
                })
            print(f"[{case['id']}] {rows[-1]['actual_status']} | expected={case['expected_status']} | correct={rows[-1]['decision_correct']}")
    fields = list(rows[0].keys())
    with (RESULTS / "evaluation_results.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    summary = {}
    for variant in ("baseline_top3", "improved_top5"):
        subset = [r for r in rows if r["variant"] == variant]
        n = len(subset)
        correct = sum(bool(r["decision_correct"]) for r in subset)
        answerable = [r for r in subset if r["expected_status"] == "answered"]
        answered_correctly = sum(r["actual_status"] == "answered" for r in answerable)
        unanswerable = [r for r in subset if r["expected_status"] == "not_found"]
        abstained_correctly = sum(r["actual_status"] == "not_found" for r in unanswerable)
        coverage = [r["answer_term_coverage"] for r in answerable if r["answer_term_coverage"] is not None]
        latencies = [r["latency_seconds"] for r in subset if r["latency_seconds"] is not None]
        summary[variant] = {
            "total": n,
            "decision_accuracy": correct / n if n else 0,
            "answerable_recall": answered_correctly / len(answerable) if answerable else 0,
            "correct_abstention_rate": abstained_correctly / len(unanswerable) if unanswerable else 0,
            "false_answer_rate": sum(r["actual_status"] == "answered" for r in unanswerable) / len(unanswerable) if unanswerable else 0,
            "mean_answer_term_coverage": statistics.mean(coverage) if coverage else None,
            "mean_latency_seconds": statistics.mean(latencies) if latencies else None,
        }

    improved = [r for r in rows if r["variant"] == "improved_top5"]
    worst_candidates = [
        r for r in improved
        if not r["decision_correct"]
        or (r["expected_status"] == "answered" and r["actual_status"] == "answered")
    ]
    worst = sorted(
        worst_candidates,
        key=lambda r: (
            r["decision_correct"],
            r["answer_term_coverage"] if r["answer_term_coverage"] is not None else 1,
        ),
    )[:3]
    report = {"summary": summary, "worst_three": worst, "method": "All numeric metrics are calculated from evaluation_results.csv by this script. Answer term coverage is a lexical proxy, not semantic grading."}
    (RESULTS / "evaluation_summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n[SUMMARY]")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("\n[WORST THREE]")
    for item in worst:
        print(f"{item['id']} | {item['category']} | decision={item['decision_correct']} | answer={item['answer'][:180]}")
    print("\n[FILES] results/evaluation_results.csv, results/evaluation_summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
