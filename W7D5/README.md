# W7D5 — Arabic RAG Reliability Evaluation

## Objective

Investigate why an Arabic-document RAG pipeline can return unstable or incomplete answers, measure retrieval behavior, compare retrieval strategies, and assess whether improved evidence retrieval produces better grounded generation.

This evaluation uses the existing Week 7 source document and Chroma collection. It does not rebuild or overwrite the original W7D2 index.

## Environment and dataset

- Source: `data/source_document.pdf` — SGDS SWARM Engineering Report, 53 pages.
- Chroma collection: `large_1600_250` — 62 chunks.
- Chunking: 1,600 characters with 250-character overlap.
- Embedding model: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`.
- Generation model: `qwen2.5:3b`, served locally through Ollama.
- Evaluation set: 10 Arabic questions (Q1–Q10).
- Curated evidence anchors: 78 across Q1–Q8. Q9–Q10 are document-absence / abstention checks and are excluded from the anchor denominator.

The source PDF and local Chroma database are intentionally excluded from Git. Recreate the local environment using the setup instructions and provide the source PDF locally before running the evaluation.

## Evaluation design

The evaluation separates three different outcomes:

1. **Execution status** — whether the retrieval or generation call completed.
2. **Retrieval evidence coverage** — how many curated evidence anchors appeared in the retrieved chunks. This is a diagnostic proxy, not exhaustive recall and not answer correctness.
3. **Human answer assessment** — whether the generated answer is correct, complete, grounded in the retrieved source, and free of unsupported claims.

A successful model call is not evidence of a correct answer. Likewise, high anchor coverage does not guarantee that the generator uses the evidence correctly.

## Retrieval results

All 50 retrieval records completed successfully. The denominator is 78 curated anchor instances across Q1–Q8.

| Retrieval method | Anchor coverage | Rate |
|---|---:|---:|
| Dense top-5 | 46/78 | 58.97% |
| BM25 top-5 | 61/78 | 78.21% |
| Balanced RRF, rank constant K=10, final top-5 | 62/78 | 79.49% |
| Balanced RRF, rank constant K=60, final top-5 | 53/78 | 67.95% |
| BM25-heavy RRF, rank constant K=60, final top-5 | 55/78 | 70.51% |

The balanced RRF K=10 configuration achieved the highest aggregate coverage, but its advantage over BM25 was only one anchor instance (1.28 percentage points). It did not win on every question:

- Q3: balanced RRF K=10 retrieved 13/13 anchors.
- Q4: BM25 retrieved 7/7; balanced RRF K=10 retrieved 2/7.
- Q5: all tested methods remained weak; Dense was highest at 3/9.
- Q1 and Q6–Q8 were strong across methods.
- Q9–Q10 were treated as absence checks rather than ordinary anchor-retrieval questions.

The BM25 result exceeded Dense by 19.24 percentage points. The findings indicate that lexical matching is valuable for this technical Arabic/English-mixed document, while fusion behavior is sensitive to the RRF rank constant and question type.

## Generation comparison

Thirty generation calls completed: ten questions across three configurations.

| Generation configuration | Completed | Average latency |
|---|---:|---:|
| Baseline Dense top-3 | 10/10 | 188.67 s |
| Control Dense top-5 | 10/10 | 133.14 s |
| Candidate balanced RRF K=10 top-5 | 10/10 | 318.38 s |

The candidate configuration was the slowest. Its improved aggregate retrieval coverage did not consistently translate into better answers. Human inspection identified examples of:

- Correct answers that remained stable across different retrieval configurations (Q1 and Q7).
- A case where the candidate produced the correct ten functional layers and two cross-cutting layers for Q2, while Dense configurations produced materially incorrect lists.
- Partial answers despite strong retrieval coverage (Q3).
- Retrieval/generation mismatch and off-target content for Q4–Q6 and Q8, including unsupported additions, incomplete lists, and output contamination in some responses.
- Correct abstention for Q9 and Q10: `مش موجود في المستند`.

These observations show why retrieval metrics and generation quality must be reported separately. No single tested configuration can be declared the universal winner from these results.

## Human review protocol

The 30 generated outputs were assessed against the question, reference answer, retrieved pages/chunks, and source context. The review dimensions are:

- Correctness: CORRECT / PARTIAL / INCORRECT / UNVERIFIED
- Completeness: COMPLETE / INCOMPLETE
- Grounding: GROUNDED / PARTIAL / UNGROUNDED
- Hallucination: YES / NO
- Reviewer notes: a short evidence-based explanation

The review is qualitative and source-grounded. It must not be represented as an automated correctness score. Where a structured review record is not present in the runner's persisted review log, the narrative findings in the final report remain the documented assessment; they are not silently fabricated as interactive form submissions.

## Q9–Q10: abstention validation

The full extracted source text was checked for the requested measured outcomes. The document does not report:
- A measured mAP result on Jetson.
- A completed field-test flight count or measured mean flight duration.

References to Jetson, test requirements, recommendations, and acceptance criteria are not evidence that those measurements were completed. The expected grounded response for both questions is therefore `مش موجود في المستند`.

## Limitations

- The 78 evidence anchors are curated evaluation targets, not an exhaustive annotation of every relevant passage.
- Anchor coverage is not equivalent to recall@k over a complete gold corpus.
- Q9–Q10 are absence checks and should not be mixed into the 78-anchor denominator.
- The evaluation uses one source document, one embedding model for the primary index, and one local generation model.
- Latency is measured in the local Ollama environment and should not be generalized to hosted inference.
- The small question set does not establish universal retrieval superiority.
- A larger Top-K may recover additional anchors but can also increase context size, latency, and irrelevant evidence. Generation quality must be checked before adopting it.

## Reproducibility

From the repository root:

```bash
cd ~/Projects/phantoms-ai-week7
source .venv/bin/activate
python -m py_compile W7D5/W7D5_Final_Arabic_RAG_Evaluation.py
python W7D5/W7D5_Final_Arabic_RAG_Evaluation.py --mode preflight
python W7D5/W7D5_Final_Arabic_RAG_Evaluation.py --mode retrieval
python W7D5/W7D5_Final_Arabic_RAG_Evaluation.py --mode generation
python W7D5/W7D5_Final_Arabic_RAG_Evaluation.py --mode review
```

Start Ollama separately with the endpoint configured by the runner and ensure `qwen2.5:3b` is available. Review mode is interactive. Existing result files should be preserved; do not overwrite or delete previous experimental evidence when reproducing the work.

## Conclusion

The investigation demonstrates that the Arabic RAG failure is not attributable to one isolated component. Retrieval method, rank fusion, question-specific lexical signals, context selection, and generation behavior all contribute. BM25 and balanced RRF K=10 improved aggregate anchor coverage over Dense retrieval, but the small aggregate difference and question-level regressions prevent a universal-best claim. The final recommendation is to retain per-question evidence inspection, use hybrid retrieval as a candidate rather than an assumed fix, and evaluate answer correctness and latency before production adoption.
