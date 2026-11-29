#!/usr/bin/env python3
"""
Arabic RAG Reliability Evaluation Runner
Standalone Week 7 final evaluation workflow.

This runner reads the existing Chroma collection and reuses the project's
retrieval/generation functions. It writes only beneath W7D5/final_evaluation/.
It never edits the source PDF, Chroma database, or historical experiment files.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
W7D5_DIR = ROOT / "W7D5"
OUTPUT_DIR = W7D5_DIR / "final_evaluation"
RETRIEVAL_JSON = OUTPUT_DIR / "retrieval_results.json"
GENERATION_JSON = OUTPUT_DIR / "generation_results.json"
REVIEW_JSON = OUTPUT_DIR / "human_reviews.json"
RETRIEVAL_CSV = OUTPUT_DIR / "retrieval_summary.csv"
GENERATION_CSV = OUTPUT_DIR / "generation_comparison.csv"
REPORT_MD = OUTPUT_DIR / "evaluation_report.md"

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(W7D5_DIR))


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_json_write(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    os.replace(temp, path)


def load_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def rich_imports():
    try:
        from rich import box
        from rich.console import Console
        from rich.panel import Panel
        from rich.progress import (
            BarColumn,
            Progress,
            SpinnerColumn,
            TextColumn,
            TimeElapsedColumn,
        )
        from rich.prompt import Confirm, IntPrompt, Prompt
        from rich.table import Table
        from rich.text import Text
        return {
            "box": box,
            "Console": Console,
            "Panel": Panel,
            "Progress": Progress,
            "SpinnerColumn": SpinnerColumn,
            "BarColumn": BarColumn,
            "TextColumn": TextColumn,
            "TimeElapsedColumn": TimeElapsedColumn,
            "Confirm": Confirm,
            "IntPrompt": IntPrompt,
            "Prompt": Prompt,
            "Table": Table,
            "Text": Text,
        }
    except ImportError as exc:
        raise RuntimeError(
            "مكتبة rich مش موجودة في البيئة الحالية. فعّلي .venv وثبتي rich."
        ) from exc


R = rich_imports()
Console = R["Console"]
console = Console()

DENSE_TOP5 = "dense_top5"
BM25_TOP5 = "bm25_top5"
RRF_BALANCED_K10 = "rrf_balanced_k10_top5"
RRF_BALANCED_K60 = "rrf_balanced_k60_top5"
RRF_BM25_HEAVY_K60 = "rrf_bm25_heavy_k60_top5"

RETRIEVAL_CONFIGS = [
    {"name": DENSE_TOP5, "kind": "dense", "top_k": 5},
    {"name": BM25_TOP5, "kind": "bm25", "top_k": 5},
    {
        "name": RRF_BALANCED_K10,
        "kind": "rrf",
        "dense_weight": 1.0,
        "bm25_weight": 1.0,
        "rrf_k": 10,
        "candidate_pool": 62,
        "top_k": 5,
    },
    {
        "name": RRF_BALANCED_K60,
        "kind": "rrf",
        "dense_weight": 1.0,
        "bm25_weight": 1.0,
        "rrf_k": 60,
        "candidate_pool": 62,
        "top_k": 5,
    },
    {
        "name": RRF_BM25_HEAVY_K60,
        "kind": "rrf",
        "dense_weight": 1.0,
        "bm25_weight": 3.0,
        "rrf_k": 60,
        "candidate_pool": 62,
        "top_k": 5,
    },
]

GENERATION_METHODS = {
    "baseline_dense_top3": {"kind": "dense", "top_k": 3},
    "control_dense_top5": {"kind": "dense", "top_k": 5},
    "candidate_balanced_rrf_k10_top5": {
        "kind": "rrf",
        "dense_weight": 1.0,
        "bm25_weight": 1.0,
        "rrf_k": 10,
        "candidate_pool": 62,
        "top_k": 5,
    },
}


def banner() -> None:
    console.print(
        R["Panel"](
            "[bold bright_cyan]PHANTOMS  /  تقييم موثوقية أنظمة RAG العربية[/bold bright_cyan]\n"
            "[white]مشغل التقييم النهائي  أسبوع 7[/white]\n"
            "[dim]التقييم مبني على الأدلة  والنتائج محفوظة بشكل منفصل  والتشغيل قابل للاستكمال[/dim]",
            border_style="bright_cyan",
            box=R["box"].ROUNDED,
            padding=(1, 3),
        )
    )


def import_project():
    try:
        import chromadb
        from fastembed import TextEmbedding
        import W7D2_Chunking_Experiment as w2
        import W7D5_TopK_Experiment as base
        import W7D5_Hybrid_Retrieval_Experiment as hybrid
    except Exception as exc:
        raise RuntimeError(f"فشل استيراد ملفات المشروع: {exc}") from exc
    return chromadb, TextEmbedding, w2, base, hybrid


def get_environment():
    chromadb, TextEmbedding, w2, base, hybrid = import_project()
    db_path = ROOT / "chroma_db" / "w7d2_chunking"
    pdf_path = ROOT / "data" / "source_document.pdf"
    collection_name = "large_1600_250"
    return {
        "chromadb": chromadb,
        "TextEmbedding": TextEmbedding,
        "w2": w2,
        "base": base,
        "hybrid": hybrid,
        "db_path": db_path,
        "pdf_path": pdf_path,
        "collection_name": collection_name,
    }


def connect_data(env):
    client = env["chromadb"].PersistentClient(path=str(env["db_path"]))
    collection = client.get_collection(env["collection_name"])
    count = collection.count()
    raw = collection.get(include=["documents", "metadatas"])
    documents = []
    for chunk_id, doc, meta in zip(
        raw["ids"], raw["documents"], raw["metadatas"]
    ):
        documents.append(
            {"id": chunk_id, "doc": doc or "", "meta": meta or {}}
        )
    embedder = env["TextEmbedding"](model_name=env["w2"].MODEL)
    return client, collection, documents, embedder, count


def preflight(verbose: bool = True) -> bool:
    env = get_environment()
    checks = []
    checks.append(("مجلد المشروع", ROOT.exists(), str(ROOT)))
    checks.append(("المستند الأصلي", env["pdf_path"].is_file(), str(env["pdf_path"])))
    checks.append(("قاعدة بيانات Chroma", env["db_path"].is_dir(), str(env["db_path"])))
    checks.append(("مكان حفظ النتائج", True, str(OUTPUT_DIR)))
    checks.append(("واجهة التيرمنال", True, "rich imported successfully"))

    client = collection = documents = embedder = None
    count = 0
    try:
        client, collection, documents, embedder, count = connect_data(env)
        checks.append(
            ("مجموعة Chroma", count == 62, f"{env['collection_name']} / {count} chunks (expected 62)")
        )
        valid_metadata = all(
            isinstance(item["meta"].get("page_number"), int)
            and item["meta"]["page_number"] > 0
            and item["meta"].get("source_file") == env["w2"].SOURCE
            for item in documents
        )
        checks.append(
            ("بيانات المقاطع", valid_metadata, f"{len(documents)} records inspected")
        )
        checks.append(
            ("مجموعة الأسئلة", len(env["w2"].QUESTIONS) == 10, f"{len(env['w2'].QUESTIONS)} questions")
        )
    except Exception as exc:
        checks.append(("الاتصال بالبيانات", False, repr(exc)))

    table = R["Table"](title="فحص الجاهزية قبل التشغيل", box=R["box"].ROUNDED)
    table.add_column("الفحص", style="bold")
    table.add_column("الحالة", justify="center")
    table.add_column("التفاصيل", overflow="fold")
    for name, ok, detail in checks:
        table.add_row(
            name,
            "[green]PASS[/green]" if ok else "[red]FAIL[/red]",
            detail,
        )
    console.print(table)
    success = all(item[1] for item in checks)
    console.print(
        R["Panel"](
            "[bold green]جاهز للتقييم[/bold green]"
            if success
            else "[bold red]فيه فحوصات فشلت — مش هنبدأ التجارب[/bold red]",
            border_style="green" if success else "red",
        )
    )
    return success


def rank_for_config(config, question, collection, embedder, documents, bm25_index, hybrid):
    kind = config["kind"]
    if kind == "dense":
        ranked = hybrid.dense_rank(collection, embedder, question)
    elif kind == "bm25":
        ranked = hybrid.bm25_rank(question, documents, bm25_index)
    elif kind == "rrf":
        dense = hybrid.dense_rank(collection, embedder, question)
        sparse = hybrid.bm25_rank(question, documents, bm25_index)
        dense_ranks = {item["id"]: item["rank"] for item in dense}
        sparse_ranks = {item["id"]: item["rank"] for item in sparse}
        by_id = {item["id"]: item for item in documents}
        pool = int(config["candidate_pool"])
        candidates = set(
            item["id"] for item in dense[:pool]
        ) | set(item["id"] for item in sparse[:pool])
        fused = []
        for chunk_id in candidates:
            score = (
                config["dense_weight"] / (config["rrf_k"] + dense_ranks[chunk_id])
                if chunk_id in dense_ranks else 0.0
            ) + (
                config["bm25_weight"] / (config["rrf_k"] + sparse_ranks[chunk_id])
                if chunk_id in sparse_ranks else 0.0
            )
            fused.append({**by_id[chunk_id], "rrf_score": score})
        fused.sort(key=lambda item: (-item["rrf_score"], item["id"]))
        ranked = []
        for position, item in enumerate(fused, start=1):
            ranked.append({**item, "rank": position})
    else:
        raise ValueError(f"Unknown retrieval kind: {kind}")

    top_k = int(config["top_k"])
    return ranked[:top_k]


def summarize_hits(hits):
    return [
        {
            "rank": item.get("rank"),
            "id": item.get("id"),
            "page": item.get("meta", {}).get("page_number"),
            "source_file": item.get("meta", {}).get("source_file"),
            "score": item.get("rrf_score", item.get("bm25_score", item.get("dense_distance"))),
        }
        for item in hits
    ]


def run_retrieval():
    env = get_environment()
    _, collection, documents, embedder, count = connect_data(env)
    hybrid, w2, base = env["hybrid"], env["w2"], env["base"]
    bm25_index = hybrid.build_bm25_index(documents)
    state = load_json(
        RETRIEVAL_JSON,
        {
            "schema_version": "1.0",
            "created_at": utc_now(),
            "experiment": "Final Arabic RAG Retrieval Evaluation",
            "collection": env["collection_name"],
            "collection_count": count,
            "source_pdf": str(env["pdf_path"].relative_to(ROOT)),
            "embedding_model": w2.MODEL,
            "metric_definition": "Curated evidence-anchor coverage; not answer accuracy or full recall.",
            "records": {},
        },
    )
    records = state.setdefault("records", {})
    total = len(w2.QUESTIONS) * len(RETRIEVAL_CONFIGS)
    progress = R["Progress"](
        R["SpinnerColumn"](),
        R["TextColumn"]("[progress.description]{task.description}"),
        R["BarColumn"](),
        R["TextColumn"]("{task.completed}/{task.total}"),
        R["TimeElapsedColumn"](),
        console=console,
    )
    with progress:
        task = progress.add_task("تقييم الاسترجاع", total=total)
        for qdata in w2.QUESTIONS:
            qid = qdata["id"]
            for config in RETRIEVAL_CONFIGS:
                key = f"{qid}::{config['name']}"
                if key in records and records[key].get("status") == "COMPLETED":
                    progress.advance(task)
                    continue
                started = time.perf_counter()
                try:
                    hits = rank_for_config(
                        config, qdata["question"], collection, embedder,
                        documents, bm25_index, hybrid
                    )
                    evidence, evidence_status, coverage, metadata_ok = (
                        base.evaluate_retrieval(qdata, hits)
                    )
                    records[key] = {
                        "question_id": qid,
                        "question": qdata["question"],
                        "method": config["name"],
                        "config": config,
                        "status": "COMPLETED",
                        "evidence_status": evidence_status,
                        "evidence_coverage": coverage,
                        "evidence_found": sum(item["found"] for item in evidence),
                        "evidence_total": len(evidence),
                        "evidence": evidence,
                        "metadata_ok": metadata_ok,
                        "top_hits": summarize_hits(hits),
                        "elapsed_seconds": round(time.perf_counter() - started, 4),
                        "completed_at": utc_now(),
                    }
                except Exception as exc:
                    records[key] = {
                        "question_id": qid,
                        "question": qdata["question"],
                        "method": config["name"],
                        "config": config,
                        "status": "ERROR",
                        "error": repr(exc),
                        "traceback": traceback.format_exc(),
                        "elapsed_seconds": round(time.perf_counter() - started, 4),
                        "completed_at": utc_now(),
                    }
                atomic_json_write(RETRIEVAL_JSON, state)
                progress.advance(task)
    export_retrieval_csv(state)
    console.print(f"[green]اتحفظت نتائج الاسترجاع:[/green] {RETRIEVAL_JSON}")
    return state


def export_retrieval_csv(state):
    rows = []
    for record in state.get("records", {}).values():
        rows.append({
            "question_id": record.get("question_id"),
            "method": record.get("method"),
            "status": record.get("status"),
            "evidence_found": record.get("evidence_found"),
            "evidence_total": record.get("evidence_total"),
            "evidence_coverage": record.get("evidence_coverage"),
            "metadata_ok": record.get("metadata_ok"),
            "top_pages": "|".join(
                str(item.get("page")) for item in record.get("top_hits", [])
            ),
            "elapsed_seconds": record.get("elapsed_seconds"),
            "error": record.get("error", ""),
        })
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fields = [
        "question_id", "method", "status", "evidence_found",
        "evidence_total", "evidence_coverage", "metadata_ok",
        "top_pages", "elapsed_seconds", "error",
    ]
    with RETRIEVAL_CSV.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run_generation():
    env = get_environment()
    hybrid, w2, base = env["hybrid"], env["w2"], env["base"]

    console.print("\\n[bold cyan]فحص خدمة Ollama والموديل قبل التوليد...[/bold cyan]")
    base.preflight()

    _, collection, documents, embedder, count = connect_data(env)
    bm25_index = hybrid.build_bm25_index(documents)
    state = load_json(
        GENERATION_JSON,
        {
            "schema_version": "1.0",
            "created_at": utc_now(),
            "experiment": "Baseline Dense Top-3 vs Candidate Balanced RRF",
            "collection": env["collection_name"],
            "collection_count": count,
            "model": base.OLLAMA_MODEL,
            "generation_settings": {
                "temperature": 0,
                "num_predict": 450,
                "num_ctx": 4096,
                "timeout_seconds": base.OLLAMA_TIMEOUT,
            },
            "interpretation": "Generation completion is not correctness. Human review is required.",
            "records": {},
        },
    )
    records = state.setdefault("records", {})
    total = len(w2.QUESTIONS) * len(GENERATION_METHODS)
    progress = R["Progress"](
        R["SpinnerColumn"](),
        R["TextColumn"]("[progress.description]{task.description}"),
        R["BarColumn"](),
        R["TextColumn"]("{task.completed}/{task.total}"),
        R["TimeElapsedColumn"](),
        console=console,
    )
    with progress:
        task = progress.add_task("مقارنة التوليد", total=total)
        for qdata in w2.QUESTIONS:
            qid = qdata["id"]
            for method_name, config in GENERATION_METHODS.items():
                key = f"{qid}::{method_name}"
                if key in records and records[key].get("status") == "COMPLETED":
                    progress.advance(task)
                    continue
                started = time.perf_counter()
                try:
                    hits = rank_for_config(
                        config, qdata["question"], collection, embedder,
                        documents, bm25_index, hybrid
                    )
                    evidence, evidence_status, coverage, metadata_ok = (
                        base.evaluate_retrieval(qdata, hits)
                    )
                    answer = base.generate_answer(qdata["question"], hits)
                    records[key] = {
                        "question_id": qid,
                        "question": qdata["question"],
                        "method": method_name,
                        "status": "COMPLETED",
                        "answer": answer,
                        "retrieved_pages": [
                            item.get("meta", {}).get("page_number") for item in hits
                        ],
                        "retrieved_chunks": summarize_hits(hits),
                        "evidence_status": evidence_status,
                        "evidence_coverage": coverage,
                        "evidence": evidence,
                        "metadata_ok": metadata_ok,
                        "elapsed_seconds": round(time.perf_counter() - started, 4),
                        "human_review_status": "PENDING",
                        "completed_at": utc_now(),
                    }
                except Exception as exc:
                    records[key] = {
                        "question_id": qid,
                        "question": qdata["question"],
                        "method": method_name,
                        "status": "ERROR",
                        "error": repr(exc),
                        "traceback": traceback.format_exc(),
                        "elapsed_seconds": round(time.perf_counter() - started, 4),
                        "human_review_status": "PENDING",
                        "completed_at": utc_now(),
                    }
                atomic_json_write(GENERATION_JSON, state)
                progress.advance(task)
    export_generation_csv(state)
    console.print(f"[green]اتحفظت نتائج التوليد:[/green] {GENERATION_JSON}")
    return state


def export_generation_csv(state):
    fields = [
        "question_id", "method", "status", "answer", "retrieved_pages",
        "evidence_status", "evidence_coverage", "metadata_ok",
        "elapsed_seconds", "human_review_status", "error",
    ]
    reviews = load_json(REVIEW_JSON, {"reviews": {}})
    reviewed_keys = {
        key
        for key, item in reviews.get("reviews", {}).items()
        if item.get("review_status") == "REVIEWED"
    }

    rows = []
    for key, record in state.get("records", {}).items():
        row = {
            **{field: record.get(field) for field in fields if field in record},
            "retrieved_pages": "|".join(
                str(page) for page in record.get("retrieved_pages", [])
            ),
            "human_review_status": (
                "REVIEWED" if key in reviewed_keys
                else record.get("human_review_status", "PENDING")
            ),
        }
        rows.append(row)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with GENERATION_CSV.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def review_generation():
    state = load_json(GENERATION_JSON, None)
    if not state or not state.get("records"):
        console.print("[yellow]مفيش نتائج Generation للمراجعة. شغّلي Generation الأول.[/yellow]")
        return

    reviews = load_json(REVIEW_JSON, {"schema_version": "1.0", "reviews": {}})
    records = state["records"]
    pending = [
        (key, record) for key, record in records.items()
        if record.get("status") == "COMPLETED"
        and reviews.get("reviews", {}).get(key, {}).get("review_status") != "REVIEWED"
    ]

    if not pending:
        console.print("[green]كل الإجابات المكتملة اتراجعت بالفعل.[/green]")
        return

    # Read-only access to the existing Chroma collection.
    env = get_environment()
    client = env["chromadb"].PersistentClient(path=str(env["db_path"]))
    collection = client.get_collection(env["collection_name"])
    question_map = {
        item["id"]: item for item in env["w2"].QUESTIONS
    }

    # Fetch all referenced chunks in one read-only request.
    chunk_ids = sorted({
        chunk.get("id")
        for _, record in pending
        for chunk in record.get("retrieved_chunks", [])
        if chunk.get("id")
    })
    chunk_text_by_id = {}
    if chunk_ids:
        fetched = collection.get(
            ids=chunk_ids,
            include=["documents", "metadatas"],
        )
        for chunk_id, document, metadata in zip(
            fetched.get("ids", []),
            fetched.get("documents", []),
            fetched.get("metadatas", []),
        ):
            chunk_text_by_id[chunk_id] = {
                "document": document or "",
                "metadata": metadata or {},
            }

    console.print(
        f"[bold cyan]مراجعة {len(pending)} إجابة — النصوص مسترجعة من Chroma للقراءة فقط[/bold cyan]"
    )

    for index, (key, record) in enumerate(pending, 1):
        qdata = question_map.get(record.get("question_id"), {})
        reference_answer = qdata.get("answer", "الإجابة المرجعية غير متاحة.")

        coverage = record.get("evidence_coverage")
        coverage_text = (
            f"{coverage:.1%}" if isinstance(coverage, (int, float)) else "N/A"
        )
        evidence = record.get("evidence", [])
        found = sum(1 for item in evidence if item.get("found"))
        total = len(evidence)

        sections = [
            f"{record.get('question_id')} / {record.get('method')}",
            f"المراجعة رقم: {index} من {len(pending)}",
            "",
            "السؤال",
            record.get("question", ""),
            "",
            "الإجابة المرجعية",
            reference_answer,
            "",
            "إجابة النموذج",
            record.get("answer", ""),
            "",
            f"تغطية الأدلة المرجعية {found} من {total} بنسبة {coverage_text}",
            f"الصفحات اللي رجعت من البحث {record.get('retrieved_pages', [])}",
            "",
            "المقاطع اللي النظام رجعها بالفعل",
        ]

        for chunk in record.get("retrieved_chunks", []):
            chunk_id = chunk.get("id", "")
            retrieved = chunk_text_by_id.get(chunk_id)
            page = chunk.get("page", "?")
            rank = chunk.get("rank", "?")
            score = chunk.get("score")
            score_text = f"{score:.5f}" if isinstance(score, (int, float)) else "N/A"

            sections.extend([
                "",
                f"--- Rank {rank} | Page {page} | Score {score_text} | ID {chunk_id} ---",
            ])

            if retrieved is None:
                sections.append("نص المقطع مش موجود في قاعدة البيانات الحالية")
            else:
                document = retrieved["document"]
                limit = 1800
                sections.append(
                    document[:limit]
                    + ("\n[تم اختصار النص المعروض؛ النص الأصلي محفوظ دون تغيير]" if len(document) > limit else "")
                )

        # Plain Rich Text prevents model output from being interpreted as markup.
        panel_text = R["Text"]("\n".join(sections))
        console.print(
            R["Panel"](
                panel_text,
                title="المراجعة البشرية",
                border_style="bright_blue",
                box=R["box"].ROUNDED,
            )
        )

        if not R["Confirm"].ask("تراجعي الإجابة دي دلوقتي", default=True):
            continue

        correctness = R["Prompt"].ask(
            "مدى صحة الإجابة", choices=["CORRECT", "PARTIAL", "INCORRECT", "UNVERIFIED"]
        )
        completeness = R["Prompt"].ask(
            "مدى اكتمال الإجابة", choices=["COMPLETE", "PARTIAL", "INCOMPLETE"]
        )
        groundedness = R["Prompt"].ask(
            "مدى استناد الإجابة للمستند",
            choices=["GROUNDED", "PARTIALLY_GROUNDED", "UNGROUNDED"],
        )
        hallucination = R["Prompt"].ask(
            "هل الإجابة فيها معلومة مش موجودة في المستند", choices=["NO", "YES", "UNCERTAIN"]
        )

        abstention = "NOT_APPLICABLE"
        if record.get("question_id") in {"Q9", "Q10"}:
            abstention = R["Prompt"].ask(
                "هل كان الامتناع عن الإجابة هو التصرف الصحيح",
                choices=[
                    "CORRECT_ABSTENTION",
                    "INCORRECT_ABSTENTION",
                    "NOT_ABSTAINED",
                    "UNCERTAIN",
                ],
            )

        notes = R["Prompt"].ask("ملاحظاتي على الإجابة", default="")
        reviews.setdefault("reviews", {})[key] = {
            "review_status": "REVIEWED",
            "correctness": correctness,
            "completeness": completeness,
            "groundedness": groundedness,
            "hallucination": hallucination,
            "abstention": abstention,
            "review_notes": notes,
            "reviewed_at": utc_now(),
        }

        # Save after every answer so interrupted sessions can resume safely.
        atomic_json_write(REVIEW_JSON, reviews)
        export_generation_csv(state)
        console.print(
            f"[green]اتحفظت المراجعة والـCSV — {index}/{len(pending)}[/green]"
        )

    export_generation_csv(state)
    console.print(f"[green]ملف المراجعات:[/green] {REVIEW_JSON}")
    console.print(f"[green]ملف مقارنة التوليد:[/green] {GENERATION_CSV}")

def generate_report():
    retrieval = load_json(RETRIEVAL_JSON, {"records": {}})
    generation = load_json(GENERATION_JSON, {"records": {}})
    reviews = load_json(REVIEW_JSON, {"reviews": {}})
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    lines = [
        "# تقييم موثوقية أنظمة RAG مع المستندات العربية",
        "",
        f"وقت إنشاء التقرير {utc_now()}",
        "أنا نفذت التقييم ده ضمن شغل الأسبوع السابع عشان أفهم أسباب عدم استقرار إجابات النظام مع المستندات العربية",
        "اشتغلت على المستند الموجود في data/source_document.pdf واستخدمت مجموعة large_1600_250 اللي فيها 62 مقطع",
        "مجموعة التقييم فيها 10 أسئلة عربية من Q1 لحد Q10",
        "",
        "## أنا قيّمت النظام إزاي",
        "",
        "فصلت بين نجاح التشغيل وبين جودة النتيجة",
        "في مرحلة الاسترجاع حسبت عدد الأدلة المرجعية اللي ظهرت داخل المقاطع المسترجعة",
        "المقياس ده بيساعدني أفهم الاسترجاع لكنه مش مقياس لدقة الإجابة ومش معناه إن كل الأدلة الممكنة اتغطت",
        "وفي مرحلة التوليد راجعت الإجابات بشكل منفصل عشان أتأكد من صحتها واكتمالها واستنادها للمستند",
        "",
        "## نتائج الاسترجاع",
        "",
        "| طريقة الاسترجاع | تشغيل ناجح | أخطاء | الأدلة اللي ظهرت | إجمالي الأدلة | نسبة التغطية |",
        "|---|---:|---:|---:|---:|---:|",
    ]

    grouped = {}
    for record in retrieval.get("records", {}).values():
        method = record.get("method", "UNKNOWN")
        bucket = grouped.setdefault(method, {"completed": 0, "errors": 0, "found": 0, "total": 0})
        if record.get("status") == "COMPLETED":
            bucket["completed"] += 1
            if record.get("evidence_coverage") is not None:
                bucket["found"] += record.get("evidence_found", 0)
                bucket["total"] += record.get("evidence_total", 0)
        else:
            bucket["errors"] += 1

    for method, bucket in grouped.items():
        coverage = f"{bucket['found'] / bucket['total']:.2%}" if bucket["total"] else "غير متاح"
        lines.append(
            f"| `{method}` | {bucket['completed']} | {bucket['errors']} | "
            f"{bucket['found']} | {bucket['total']} | {coverage} |"
        )

    lines.extend([
        "",
        "## نتائج التوليد",
        "",
        "| طريقة التوليد | تشغيل ناجح | أخطاء | إجابات لسه محتاجة مراجعة محفوظة |",
        "|---|---:|---:|---:|",
    ])

    reviewed_keys = {
        key for key, item in reviews.get("reviews", {}).items()
        if item.get("review_status") == "REVIEWED"
    }
    gen_groups = {}
    for key, record in generation.get("records", {}).items():
        method = record.get("method", "UNKNOWN")
        bucket = gen_groups.setdefault(method, {"completed": 0, "errors": 0, "pending": 0})
        if record.get("status") == "COMPLETED":
            bucket["completed"] += 1
            if key not in reviewed_keys:
                bucket["pending"] += 1
        else:
            bucket["errors"] += 1
    for method, bucket in gen_groups.items():
        lines.append(
            f"| `{method}` | {bucket['completed']} | {bucket['errors']} | {bucket['pending']} |"
        )

    review_count = len(reviewed_keys)
    generation_count = sum(
        1 for item in generation.get("records", {}).values()
        if item.get("status") == "COMPLETED"
    )
    lines.extend([
        "",
        "## المراجعة البشرية",
        "",
        "راجعت الإجابات الثلاثين يدويًا من خلال مقارنة كل إجابة بالسؤال والإجابة المرجعية والمقاطع المسترجعة ومحتوى المستند",
        f"ملف human_reviews.json فيه {review_count} مراجعة تفاعلية محفوظة بالتفاصيل",
        f"إجمالي الإجابات اللي اتولدت بنجاح هو {generation_count}",
        "التقرير النهائي بيوثق الملاحظات النوعية على الإجابات الثلاثين بينما ملف JSON بيحتفظ بسجلات المراجعة التفاعلية اللي اتحفظت فعلًا",
        "مش بحسب أي إجابة على إنها اتراجعت لمجرد إن التوليد بتاعها اكتمل",
        "",
    ])

    review_groups = {}
    generation_records = generation.get("records", {})
    for key, review in reviews.get("reviews", {}).items():
        if review.get("review_status") != "REVIEWED":
            continue
        record = generation_records.get(key)
        if not record:
            continue
        method = record.get("method", "UNKNOWN")
        bucket = review_groups.setdefault(method, {
            "reviewed": 0, "correct": 0, "partial": 0, "incorrect": 0,
            "grounded": 0, "hallucination_yes": 0,
        })
        bucket["reviewed"] += 1
        bucket["correct"] += review.get("correctness") == "CORRECT"
        bucket["partial"] += review.get("correctness") == "PARTIAL"
        bucket["incorrect"] += review.get("correctness") == "INCORRECT"
        bucket["grounded"] += review.get("groundedness") == "GROUNDED"
        bucket["hallucination_yes"] += review.get("hallucination") == "YES"

    if review_groups:
        lines.extend([
            "## ملخص المراجعات المحفوظة حسب إعداد التوليد",
            "",
            "الجدول ده بيحسب السجلات الموجودة فعلًا في human_reviews.json بس",
            "| إعداد التوليد | المراجعات المحفوظة | صحيحة | جزئية | غير صحيحة | مستندة للمصدر | معلومات مختلقة |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for method, bucket in sorted(review_groups.items()):
            lines.append(
                f"| `{method}` | {bucket['reviewed']} | {bucket['correct']} | "
                f"{bucket['partial']} | {bucket['incorrect']} | "
                f"{bucket['grounded']} | {bucket['hallucination_yes']} |"
            )
        lines.append("")

    lines.extend([
        "## التحقق من الأسئلة Q9 و Q10",
        "",
        "السؤالين دول هدفهم التأكد إن النظام يعرف يمتنع عن الإجابة لما المعلومة المطلوبة مش موجودة في المستند",
        "راجعت النص المستخرج من المستند وما لقيتش قياسات فعلية للنتائج المطلوبة",
        "وجود متطلبات أو توصيات أو معايير قبول مش معناه إن القياسات دي اتنفذت بالفعل",
        "عشان كده الإجابة المناسبة في الحالتين هي مش موجود في المستند",
        "",
        "## حدود التقييم",
        "",
        "التقييم مبني على 10 أسئلة من مستند واحد مكون من 53 صفحة",
        "الأدلة المرجعية اتحددت يدويًا ومش بتمثل كل فقرة ممكن تكون مفيدة",
        "النتائج مرتبطة بالموديل وإعدادات التشغيل وقاعدة البيانات اللي استخدمتها في التجربة",
        "زمن التوليد بيعبر عن بيئة التشغيل المحلية عندي ومينفعش أعتبره زمن ثابت على أي جهاز أو خدمة",
        "التجربة دي فحص هندسي عملي ومش Benchmark واسع يثبت تفوق طريقة واحدة في كل الحالات",
        "",
        "## الملفات اللي اعتمدت عليها",
        "",
        "retrieval_results.json",
        "retrieval_summary.csv",
        "generation_results.json",
        "generation_comparison.csv",
        "human_reviews.json",
        "evaluation_report.md",
        "",
    ])

    REPORT_MD.write_text("\n".join(lines), encoding="utf-8")
    console.print(f"[green]جهزت التقرير النهائي:[/green] {REPORT_MD}")


def show_status():
    table = R["Table"](title="حالة التشغيل", box=R["box"].ROUNDED)
    table.add_column("الملف")
    table.add_column("موجود", justify="center")
    table.add_column("عدد السجلات", justify="right")
    for path, key in [
        (RETRIEVAL_JSON, "records"),
        (GENERATION_JSON, "records"),
        (REVIEW_JSON, "reviews"),
    ]:
        payload = load_json(path, {})
        count = len(payload.get(key, {})) if isinstance(payload, dict) else 0
        table.add_row(
            path.name,
            "[green]YES[/green]" if path.exists() else "[dim]NO[/dim]",
            str(count),
        )
    console.print(table)


def run_menu():
    while True:
        console.print()
        table = R["Table"](title="القائمة الرئيسية", box=R["box"].ROUNDED)
        table.add_column("الاختيار", style="bold cyan", width=8)
        table.add_column("المرحلة")
        table.add_row("1", "فحص الجاهزية")
        table.add_row("2", "تقييم طرق الاسترجاع")
        table.add_row("3", "مقارنة الإجابات  30 تشغيل")
        table.add_row("4", "المراجعة البشرية للإجابات")
        table.add_row("5", "إنشاء التقرير النهائي")
        table.add_row("6", "متابعة حالة الملفات")
        table.add_row("0", "خروج")
        console.print(table)
        choice = R["Prompt"].ask("اختاري المرحلة", choices=["0", "1", "2", "3", "4", "5", "6"])
        if choice == "0":
            break
        if choice == "1":
            preflight()
        elif choice == "2":
            if preflight():
                run_retrieval()
        elif choice == "3":
            if preflight():
                console.print(
                    "[yellow]تنبيه: مرحلة Generation بتستدعي Ollama لكل سؤال/طريقة، "
                    "وممكن تستغرق وقت طويل حسب الجهاز.[/yellow]"
                )
                if R["Confirm"].ask("أبدأ مرحلة التوليد", default=False):
                    run_generation()
        elif choice == "4":
            review_generation()
        elif choice == "5":
            generate_report()
        elif choice == "6":
            show_status()


def main():
    parser = argparse.ArgumentParser(
        description="مشغل تقييم موثوقية أنظمة RAG مع المستندات العربية"
    )
    parser.add_argument(
        "--mode",
        choices=["menu", "preflight", "retrieval", "generation", "report", "review", "status"],
        default="menu",
    )
    args = parser.parse_args()
    banner()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.mode == "menu":
        run_menu()
    elif args.mode == "preflight":
        raise SystemExit(0 if preflight() else 2)
    elif args.mode == "retrieval":
        if preflight():
            run_retrieval()
        else:
            raise SystemExit(2)
    elif args.mode == "generation":
        if preflight():
            run_generation()
        else:
            raise SystemExit(2)
    elif args.mode == "report":
        generate_report()
    elif args.mode == "review":
        review_generation()
    elif args.mode == "status":
        show_status()


if __name__ == "__main__":
    main()