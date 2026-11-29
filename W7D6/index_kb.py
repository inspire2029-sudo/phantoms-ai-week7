from __future__ import annotations

import os
import re
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from fastembed import TextEmbedding

load_dotenv()

ROOT = Path(__file__).resolve().parent
KB = ROOT / 'knowledge_base'
DB = Path(os.getenv('CHROMA_PATH', str(ROOT / 'chroma_db')))
COLLECTION = os.getenv('CHROMA_COLLECTION', 'docker_support')
MODEL = os.getenv('EMBED_MODEL', 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')

def main() -> int:
    files = sorted(KB.glob('*.md'))
    if not 8 <= len(files) <= 15:
        raise SystemExit(f'Expected 8-15 source files; found {len(files)}. Run python build_kb.py first.')
    model = TextEmbedding(model_name=MODEL)
    client = chromadb.PersistentClient(path=str(DB))
    try:
        client.delete_collection(COLLECTION)
    except Exception:
        pass
    col = client.create_collection(COLLECTION, metadata={'hnsw:space': 'cosine'})
    ids, docs, metas = [], [], []
    for path in files:
        content = path.read_text(encoding='utf-8')
        url = next((line[7:].strip() for line in content.splitlines() if line.startswith('Source: ')), '')
        paragraphs = [p.strip() for p in re.split(r'\n\s*\n', content) if len(p.strip()) > 80]
        for p_index, paragraph in enumerate(paragraphs):
            start = 0
            while start < len(paragraph):
                chunk = paragraph[start:start + 1100]
                if len(chunk) >= 80:
                    cid = f'{path.stem}_{p_index}_{start}'
                    ids.append(cid); docs.append(chunk)
                    metas.append({'source': path.stem, 'url': url, 'chunk_id': cid})
                if start + 1100 >= len(paragraph): break
                start += 950
    for offset in range(0, len(docs), 64):
        batch = docs[offset:offset + 64]
        vectors = [v.tolist() for v in model.embed(batch)]
        col.upsert(ids=ids[offset:offset + 64], documents=batch, metadatas=metas[offset:offset + 64], embeddings=vectors)
    print(f'[INDEX] {col.count()} chunks from {len(files)} official documentation pages.')
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
