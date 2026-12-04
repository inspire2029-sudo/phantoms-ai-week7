from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
load_dotenv(PROJECT_ROOT / ".env")

import chromadb
from fastembed import TextEmbedding
import W7D2_Chunking_Experiment as w2

DB_PATH = Path(os.getenv("CHROMA_PATH", str(PROJECT_ROOT / "chroma_db" / "w7d2_chunking")))
COLLECTION_NAME = os.getenv("CHROMA_COLLECTION", "large_1600_250")
EMBED_MODEL = os.getenv(
    "EMBED_MODEL",
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
)
SOURCE_PDF = PROJECT_ROOT / "data" / "source_document.pdf"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Create the W7D6 Chroma collection once, or verify the existing W7D2 collection."
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Delete and rebuild only the configured collection",
    )
    args = parser.parse_args()

    if not SOURCE_PDF.is_file():
        print(f"[ERROR] Source document not found: {SOURCE_PDF}")
        print("[ACTION] Put the source PDF at data/source_document.pdf")
        return 1

    client = chromadb.PersistentClient(path=str(DB_PATH))
    existing_names = {item.name for item in client.list_collections()}

    if COLLECTION_NAME in existing_names and not args.rebuild:
        collection = client.get_collection(COLLECTION_NAME)
        count = collection.count()
        if count < 1:
            print(f"[ERROR] Collection '{COLLECTION_NAME}' exists but is empty")
            return 1
        print("[INDEX] Existing collection found")
        print(f"[INDEX] Collection: {COLLECTION_NAME}")
        print(f"[INDEX] Chunks: {count}")
        print(f"[INDEX] Database: {DB_PATH}")
        print("[INDEX] No indexing was performed")
        return 0

    if COLLECTION_NAME in existing_names:
        client.delete_collection(COLLECTION_NAME)
        print(f"[INDEX] Removed collection '{COLLECTION_NAME}' before rebuilding")

    pages, page_count = w2.load_pages()
    config = next(
        (
            item for item in w2.CONFIGS
            if item["name"] == COLLECTION_NAME
        ),
        None,
    )
    if config is None:
        print(f"[ERROR] No chunking configuration matches '{COLLECTION_NAME}'")
        return 1

    chunks = w2.split_chunks(pages, config)
    print(f"[SOURCE] PDF pages: {page_count}")
    print(f"[SOURCE] Text pages: {len(pages)}")
    print(f"[MODEL] Loading embedding model: {EMBED_MODEL}")

    embedder = TextEmbedding(model_name=EMBED_MODEL)
    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )
    w2.index_chunks(collection, embedder, chunks)

    print("[INDEX] Indexing completed")
    print(f"[INDEX] Collection: {COLLECTION_NAME}")
    print(f"[INDEX] Chunks: {collection.count()}")
    print(f"[INDEX] Database: {DB_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
