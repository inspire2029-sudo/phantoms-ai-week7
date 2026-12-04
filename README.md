# PHANTOMS AI — Week 7

This repository contains the Week 7 vector database, chunking benchmark, and grounded RAG pipeline exercises.

## Repository layout

```text
.
├── W7D1_Vector_DB.py
├── W7D2_Vector_DB_Chunking.md
├── W7D3/
│   ├── README.md
│   └── W7D3_RAG_Pipeline.py
├── W7D4/
│   ├── README.md
│   ├── W7D3_RAG_Pipeline_BASELINE.py
│   └── W7D4_RAG_Debugging.py
├── data/
│   └── README.md
├── evidence/
│   └── README.md
├── requirements.txt
└── .gitignore
```

## Source document

Use the same 53-page source report for all four days:

`SGDS_SWARM_Engineering_Report_Civil_Edition(4) (1).pdf`

Place it locally at `data/source_document.pdf`. The source PDF and generated ChromaDB data are intentionally not committed.

## Week 7 deliverables

### Day 1 — Vector Database

- [W7D1_Vector_DB.py](W7D1_Vector_DB.py)

### Day 2 — Chunking and retrieval benchmark

- [W7D2_Vector_DB_Chunking.md](W7D2_Vector_DB_Chunking.md)

The documented selected configuration is Large: 1600 characters with 250-character overlap, stored in the `large_1600_250` collection under `chroma_db/w7d2_chunking`.

### Day 3 — RAG Pipeline

- [W7D3 documentation and runbook](W7D3/README.md)
- [W7D3 executable pipeline](W7D3/W7D3_RAG_Pipeline.py)

W7D3 reuses the existing W7D2 Chroma collection. It does not silently rebuild a replacement database. The pipeline runs ten questions with RAG and Q1, Q9, and Q10 without RAG. It checkpoints JSON and CSV results after every question so interrupted runs can resume.

### Day 4 — RAG debugging

- [W7D4 debugging guide and fault-injection experiments](W7D4/README.md)
- [W7D4 debugging runner](W7D4/W7D4_RAG_Debugging.py)
- [Unmodified W7D3 baseline copy](W7D4/W7D3_RAG_Pipeline_BASELINE.py)



### Day 5 — Arabic RAG reliability evaluation

- [Final evaluation report and methodology](W7D5/README.md)
- [Evaluation runner](W7D5/W7D5_Final_Arabic_RAG_Evaluation.py)

Day 5 evaluates retrieval, generation, and human-reviewed answer quality separately. It compares Dense, BM25, and Reciprocal Rank Fusion (RRF) retrieval configurations against 78 manually defined reference evidence items across ten Arabic questions.

The recorded retrieval results are:

| Configuration | Evidence coverage |
|---|---:|
| Dense Top 5 | 46 / 78 (58.97%) |
| BM25 Top 5 | 61 / 78 (78.21%) |
| Balanced RRF, K=10, Top 5 | 62 / 78 (79.49%) |
| Balanced RRF, K=60, Top 5 | 53 / 78 (67.95%) |
| BM25-heavy RRF, K=60, Top 5 | 55 / 78 (70.51%) |

The one-item difference between BM25 and Balanced RRF K=10 is not sufficient to establish a universally superior retriever. Generation latency and human review are evaluated independently from retrieval coverage.

The evaluation also includes two questions designed to test abstention when requested measurements are absent from the source report. The report distinguishes the 30 generation attempts from the 11 detailed interactive human-review records saved in the current evidence file.

The source PDF, local Chroma database, and generated run artifacts remain local and are not committed. See the Day 5 report for limitations, reproducibility requirements, and interpretation.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

For Fedora, follow the detailed Ollama and execution instructions in [W7D3/README.md](W7D3/README.md).

## Evidence and generated files

- Keep the original PDF at `data/source_document.pdf` locally.
- ChromaDB files and run outputs are generated locally and ignored by Git.
- The `evidence/` directory is reserved for terminal screenshots documenting successful command execution. W7D4 logs and experimental indexes are generated locally and excluded from Git.

See each day’s document for methodology, configuration, evaluation criteria, and known limitations.

### Day 6 — تحويل RAG لتطبيق قابل للاستخدام

- [W7D6 — توثيق التطبيق والتشغيل](W7D6/README.md)
- [ملف التسليم الموحّد](W7D6/W7D6_Submission.md)
- [FastAPI Backend](W7D6/app.py)
- [واجهة المستخدم](W7D6/static/index.html)
- [فصل الـ Indexing](W7D6/indexing.py)

التطبيق بيستخدم FastAPI لواجهة الـ API وواجهة عربية بسيطة للسؤال وعرض الإجابة والمصادر. بيعيد استخدام قاعدة W7D2 الموجودة بالفعل، وبيفصل تجهيز الـ Indexing عن تشغيل الأسئلة. حالات السؤال الفاضي وعدم وجود دليل وتعطل النموذج ليها استجابات واضحة.

**تشغيل التطبيق في أربع خطوات:**

1. إنشاء البيئة وتثبيت المتطلبات ونسخ W7D6/.env.example إلى .env.
2. تشغيل python W7D6/indexing.py للتحقق من قاعدة البيانات أو تجهيزها مرة واحدة.
3. تشغيل Ollama ثم uvicorn W7D6.app:app --host 127.0.0.1 --port 8000.
4. فتح http://127.0.0.1:8000 في المتصفح.

صورة الواجهة بعد التشغيل: evidence/W7D6_interface.png.
