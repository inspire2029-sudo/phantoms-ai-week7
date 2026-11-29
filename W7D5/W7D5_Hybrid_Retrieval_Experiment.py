from __future__ import annotations

import csv
import json
import math
import re
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "W7D5"))

import W7D5_TopK_Experiment as base

w2 = base.w2

DB_PATH = base.DB_PATH
COLLECTION_NAME = base.COLLECTION_NAME
SOURCE_NAME = base.SOURCE_NAME
EMBED_MODEL = base.EMBED_MODEL
OLLAMA_MODEL = base.OLLAMA_MODEL
OLLAMA_URL = base.OLLAMA_URL
OLLAMA_TIMEOUT = base.OLLAMA_TIMEOUT

OUTPUT_DIR = ROOT / "W7D5" / "hybrid_experiment_results"
JSON_FILE = OUTPUT_DIR / "W7D5_hybrid_retrieval_results.json"
CSV_FILE = OUTPUT_DIR / "W7D5_hybrid_retrieval_comparison.csv"

EXPECTED_CHUNKS = 62
FINAL_TOP_K = 5
CANDIDATE_POOL = 20
RRF_K = 60
BM25_K1 = 1.5
BM25_B = 0.75

METHODS = ("dense", "bm25", "hybrid")

CONFIG = {
    "collection": COLLECTION_NAME,
    "source": SOURCE_NAME,
    "expected_chunks": EXPECTED_CHUNKS,
    "embedding_model": EMBED_MODEL,
    "ollama_model": OLLAMA_MODEL,
    "ollama_url": OLLAMA_URL,
    "ollama_timeout": OLLAMA_TIMEOUT,
    "methods": list(METHODS),
    "final_top_k": FINAL_TOP_K,
    "candidate_pool": CANDIDATE_POOL,
    "bm25": {
        "k1": BM25_K1,
        "b": BM25_B,
        "tokenization": (
            "NFKC, remove combining marks and tatweel, "
            "remove bidi controls, casefold, Unicode word tokens"
        ),
        "stemming": False,
        "stopword_removal": False,
    },
    "rrf": {
        "constant_k": RRF_K,
        "formula": "sum(1 / (RRF_K + rank))",
    },
    "generation": {
        "temperature": 0,
        "num_predict": 450,
        "num_ctx": 4096,
        "keep_alive": "10m",
        "system_prompt": base.SYSTEM_PROMPT,
    },
    "evidence_evaluation": (
        "Same W7D2 anchor substring matching and page matching "
        "used by W7D5; Q9 and Q10 are absence checks."
    ),
}


def save_results(data: dict) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    temp_json = JSON_FILE.with_suffix(".json.tmp")
    temp_json.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temp_json.replace(JSON_FILE)

    fields = [
        "question_id",
        "method",
        "question",
        "answer",
        "status",
        "evidence_status",
        "evidence_found",
        "evidence_total",
        "evidence_coverage",
        "top_pages",
        "top_scores",
        "metadata_ok",
        "elapsed_seconds",
        "error",
    ]

    temp_csv = CSV_FILE.with_suffix(".csv.tmp")
    with temp_csv.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()

        for record in data["records"].values():
            evidence = record.get("evidence", [])
            total = len(evidence)
            retrieved = record.get("retrieved", [])

            writer.writerow({
                "question_id": record.get("question_id", ""),
                "method": record.get("method", ""),
                "question": record.get("question", ""),
                "answer": record.get("answer", ""),
                "status": record.get("status", ""),
                "evidence_status": record.get("evidence_status", ""),
                "evidence_found": (
                    sum(item["found"] for item in evidence) if total else ""
                ),
                "evidence_total": total if total else "",
                "evidence_coverage": record.get("evidence_coverage"),
                "top_pages": " > ".join(
                    f'p.{hit.get("page", "?")}' for hit in retrieved
                ),
                "top_scores": " | ".join(
                    (
                        f'dense={hit.get("dense_distance")};'
                        f'bm25={hit.get("bm25_score")};'
                        f'rrf={hit.get("rrf_score")}'
                    )
                    for hit in retrieved
                ),
                "metadata_ok": record.get("metadata_ok", ""),
                "elapsed_seconds": record.get("elapsed_seconds", ""),
                "error": record.get("error", ""),
            })

    temp_csv.replace(CSV_FILE)


def load_results() -> dict:
    if not JSON_FILE.exists():
        return {
            "experiment": "W7D5 Dense vs BM25 vs Hybrid Retrieval",
            "config": CONFIG,
            "records": {},
        }

    data = json.loads(JSON_FILE.read_text(encoding="utf-8"))

    if data.get("config") != CONFIG:
        raise RuntimeError(
            "Checkpoint configuration mismatch. "
            "Do not mix results from different experiment settings."
        )

    if not isinstance(data.get("records"), dict):
        raise RuntimeError("Invalid checkpoint: records must be a dictionary.")

    return data


def normalize_tokens(text: str) -> list[str]:
    text = unicodedata.normalize("NFKC", text or "")
    text = "".join(
        char for char in text
        if unicodedata.category(char) != "Mn"
    ).replace("ـ", "")

    text = re.sub(
        r"[\u200e\u200f\u202a-\u202e\u2066-\u2069\ufeff]",
        "",
        text,
    )
    text = text.casefold()

    return re.findall(r"[^\W_]+", text, flags=re.UNICODE)


def build_bm25_index(documents: list[dict]) -> dict:
    tokenized = [
        normalize_tokens(item["doc"])
        for item in documents
    ]

    doc_count = len(tokenized)
    if not doc_count:
        raise RuntimeError("Cannot build BM25 index from an empty collection.")

    lengths = [len(tokens) for tokens in tokenized]
    average_length = sum(lengths) / doc_count if doc_count else 0

    document_frequency = Counter()
    for tokens in tokenized:
        document_frequency.update(set(tokens))

    idf = {
        term: math.log(
            1 + (doc_count - frequency + 0.5) / (frequency + 0.5)
        )
        for term, frequency in document_frequency.items()
    }

    return {
        "tokenized": tokenized,
        "lengths": lengths,
        "average_length": average_length,
        "idf": idf,
        "document_frequency": document_frequency,
        "document_count": doc_count,
    }


def bm25_rank(question: str, documents: list[dict], index: dict) -> list[dict]:
    query_tokens = normalize_tokens(question)
    query_terms = list(dict.fromkeys(query_tokens))

    average_length = index["average_length"]
    scores = []

    for position, item in enumerate(documents):
        frequencies = Counter(index["tokenized"][position])
        document_length = index["lengths"][position]
        score = 0.0

        for term in query_terms:
            term_frequency = frequencies.get(term, 0)
            if not term_frequency:
                continue

            inverse_frequency = index["idf"].get(term, 0.0)

            denominator = term_frequency + BM25_K1 * (
                1 - BM25_B
                + BM25_B * (
                    document_length / average_length
                    if average_length else 0
                )
            )

            score += (
                inverse_frequency
                * term_frequency
                * (BM25_K1 + 1)
                / denominator
            )

        scores.append({
            **item,
            "bm25_score": float(score),
        })

    scores.sort(key=lambda item: (-item["bm25_score"], item["id"]))

    for rank, item in enumerate(scores, start=1):
        item["rank"] = rank

    return scores


def dense_rank(collection, embedder, question: str) -> list[dict]:
    vector = next(embedder.embed([question])).tolist()

    result = collection.query(
        query_embeddings=[vector],
        n_results=min(EXPECTED_CHUNKS, collection.count()),
        include=["documents", "metadatas", "distances"],
    )

    ranked = []

    for position, (chunk_id, document, metadata, distance) in enumerate(
        zip(
            result["ids"][0],
            result["documents"][0],
            result["metadatas"][0],
            result["distances"][0],
        ),
        start=1,
    ):
        ranked.append({
            "rank": position,
            "id": chunk_id,
            "doc": document,
            "meta": metadata,
            "dense_distance": float(distance),
        })

    return ranked


def hybrid_rank(
    dense_results: list[dict],
    bm25_results: list[dict],
) -> list[dict]:
    fused = {}

    for results in (dense_results[:CANDIDATE_POOL], bm25_results[:CANDIDATE_POOL]):
        for item in results:
            chunk_id = item["id"]

            if chunk_id not in fused:
                fused[chunk_id] = {
                    **item,
                    "rrf_score": 0.0,
                    "dense_rank": None,
                    "bm25_rank": None,
                }

            if "dense_distance" in item:
                fused[chunk_id]["dense_distance"] = item["dense_distance"]
                fused[chunk_id]["dense_rank"] = item["rank"]

            if "bm25_score" in item:
                fused[chunk_id]["bm25_score"] = item["bm25_score"]
                fused[chunk_id]["bm25_rank"] = item["rank"]

            fused[chunk_id]["rrf_score"] += 1.0 / (RRF_K + item["rank"])

    ranked = sorted(
        fused.values(),
        key=lambda item: (-item["rrf_score"], item["id"]),
    )

    for rank, item in enumerate(ranked, start=1):
        item["rank"] = rank

    return ranked


def evaluate_retrieval(question_data: dict, hits: list[dict]):
    evidence = []

    for item in question_data["evidence"]:
        anchor = w2.norm(item["anchor"])

        match = next(
            (
                hit for hit in hits
                if hit["meta"].get("page_number") == item["page"]
                and anchor in w2.norm(hit["doc"])
            ),
            None,
        )

        evidence.append({
            "anchor": item["anchor"],
            "page": item["page"],
            "found": match is not None,
            "rank": match["rank"] if match else None,
            "chunk_id": match["id"] if match else None,
        })

    if question_data.get("absence_check"):
        status, coverage = "ABSENCE_CHECK", None
    else:
        found = sum(item["found"] for item in evidence)
        total = len(evidence)
        coverage = found / total if total else 0.0
        status = (
            "YES" if found == total
            else "PARTIAL" if found
            else "NO"
        )

    metadata_ok = bool(hits) and all(
        hit["meta"].get("source_file") == SOURCE_NAME
        and isinstance(hit["meta"].get("page_number"), int)
        and hit["meta"]["page_number"] > 0
        for hit in hits
    )

    return evidence, status, coverage, metadata_ok


def serialize_hits(hits: list[dict]) -> tuple[list[dict], list[dict]]:
    summary = []
    full = []

    for hit in hits:
        metadata = hit["meta"]

        summary.append({
            "rank": hit["rank"],
            "id": hit["id"],
            "page": metadata.get("page_number"),
            "source_file": metadata.get("source_file"),
            "dense_distance": hit.get("dense_distance"),
            "bm25_score": hit.get("bm25_score"),
            "rrf_score": hit.get("rrf_score"),
            "dense_rank": hit.get("dense_rank"),
            "bm25_rank": hit.get("bm25_rank"),
            "preview": re.sub(r"\s+", " ", hit["doc"])[:500],
        })

        full.append({
            "rank": hit["rank"],
            "id": hit["id"],
            "page": metadata.get("page_number"),
            "source_file": metadata.get("source_file"),
            "dense_distance": hit.get("dense_distance"),
            "bm25_score": hit.get("bm25_score"),
            "rrf_score": hit.get("rrf_score"),
            "dense_rank": hit.get("dense_rank"),
            "bm25_rank": hit.get("bm25_rank"),
            "document": hit["doc"],
        })

    return summary, full


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("[PREFLIGHT] Checking the existing W7D5 environment...")
    base.preflight()

    print("[EMBEDDINGS] Loading the existing embedding model...")
    from fastembed import TextEmbedding
    import chromadb

    embedder = TextEmbedding(model_name=EMBED_MODEL)

    print("[CHROMA] Opening the existing collection (read-only queries)...")
    client = chromadb.PersistentClient(path=str(DB_PATH))
    collection = client.get_collection(name=COLLECTION_NAME)

    count = collection.count()
    print(f"[COLLECTION] {COLLECTION_NAME}: {count} chunks")

    if count != EXPECTED_CHUNKS:
        raise RuntimeError(
            f"Expected {EXPECTED_CHUNKS} chunks, found {count}."
        )

    print("[BM25] Loading all documents from the existing collection...")
    stored = collection.get(
        include=["documents", "metadatas"],
    )

    documents = []
    for chunk_id, document, metadata in zip(
        stored["ids"],
        stored["documents"],
        stored["metadatas"],
    ):
        if document is None or metadata is None:
            raise RuntimeError(f"Missing document or metadata for {chunk_id}.")

        documents.append({
            "id": chunk_id,
            "doc": document,
            "meta": metadata,
        })

    if len(documents) != EXPECTED_CHUNKS:
        raise RuntimeError(
            f"Expected {EXPECTED_CHUNKS} stored documents, "
            f"found {len(documents)}."
        )

    bm25_index = build_bm25_index(documents)
    data = load_results()
    records = data["records"]

    total_runs = len(w2.QUESTIONS) * len(METHODS)
    print(f"[QUESTIONS] {len(w2.QUESTIONS)}")
    print(f"[METHODS] {METHODS}")
    print(f"[RUNS] {total_runs}")
    print(
        f"[CONFIG] Dense/BM25 candidate pool={CANDIDATE_POOL}, "
        f"RRF k={RRF_K}, final Top-K={FINAL_TOP_K}"
    )
    print("[SAFETY] No collection creation, deletion, or re-indexing.")

    for question_data in w2.QUESTIONS:
        question_id = question_data["id"]
        question = question_data["question"]

        print(f"\n{'=' * 90}")
        print(f"[QUESTION] {question_id}: {question}")

        dense_results = dense_rank(collection, embedder, question)
        bm25_results = bm25_rank(question, documents, bm25_index)
        hybrid_results = hybrid_rank(dense_results, bm25_results)

        method_results = {
            "dense": dense_results[:FINAL_TOP_K],
            "bm25": bm25_results[:FINAL_TOP_K],
            "hybrid": hybrid_results[:FINAL_TOP_K],
        }

        for method in METHODS:
            key = f"{question_id}_{method}_top{FINAL_TOP_K}"

            if key in records and not records[key].get("error"):
                print(f"[SKIP] {key} already completed.")
                continue

            hits = method_results[method]
            print(f"\n[RUN] {key}")
            started = time.perf_counter()

            try:
                evidence, evidence_status, coverage, metadata_ok = (
                    evaluate_retrieval(question_data, hits)
                )

                answer = base.generate_answer(question, hits)
                retrieved, retrieved_full = serialize_hits(hits)

                records[key] = {
                    "question_id": question_id,
                    "method": method,
                    "top_k": FINAL_TOP_K,
                    "question": question,
                    "answer": answer,
                    "status": (
                        "ABSTAINED" if base.ABSTAIN in answer
                        else "GENERATED_REQUIRES_REVIEW"
                    ),
                    "evidence": evidence,
                    "evidence_status": evidence_status,
                    "evidence_coverage": coverage,
                    "metadata_ok": metadata_ok,
                    "retrieved": retrieved,
                    "retrieved_full": retrieved_full,
                    "elapsed_seconds": round(
                        time.perf_counter() - started, 3
                    ),
                    "error": "",
                }

                save_results(data)

                found = sum(item["found"] for item in evidence)
                total = len(evidence)

                print(
                    f"[DONE] {key} | evidence={found}/"
                    f'{total if total else "N/A"}'
                    f" | {evidence_status}"
                    f" | metadata_ok={metadata_ok}"
                    f" | {records[key]['elapsed_seconds']}s"
                )
                print(f"[ANSWER] {answer}")

            except Exception as exc:
                records[key] = {
                    "question_id": question_id,
                    "method": method,
                    "top_k": FINAL_TOP_K,
                    "question": question,
                    "error": f"{type(exc).__name__}: {exc}",
                    "elapsed_seconds": round(
                        time.perf_counter() - started, 3
                    ),
                }
                save_results(data)
                print(f"[ERROR] {key}: {records[key]['error']}")
                print("[STOP] Checkpoint saved; execution halted.")
                raise

    completed = sum(
        1 for record in records.values()
        if not record.get("error")
    )

    print("\n===== HYBRID RETRIEVAL EXPERIMENT COMPLETE =====")
    print(f"Valid runs: {completed}/{total_runs}")
    print(f"JSON: {JSON_FILE}")
    print(f"CSV:  {CSV_FILE}")
    print("Answer correctness still requires manual review.")


if __name__ == "__main__":
    main()
