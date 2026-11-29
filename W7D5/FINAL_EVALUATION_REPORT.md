# W7D5 Final Evaluation Report

## Executive summary

This investigation evaluated an Arabic RAG pipeline over a 53-page technical engineering report. It measured retrieval evidence coverage across five configurations, compared three generation configurations, and used human inspection to distinguish successful execution from correct, complete, source-grounded answers.

**Main result:** BM25 and balanced Reciprocal Rank Fusion (RRF) improved aggregate curated-anchor coverage over Dense top-5 retrieval. Balanced RRF with rank constant K=10 achieved 62/78 (79.49%), only one anchor above BM25's 61/78 (78.21%). However, question-level regressions and generation quality prevent declaring one configuration universally best.

## System under test

| Component | Configuration |
|---|---|
| Source document | SGDS SWARM Engineering Report, 53 pages |
| Vector collection | `large_1600_250` |
| Chunk count | 62 |
| Chunking | 1,600 characters / 250 overlap |
| Embedding | multilingual MiniLM L12 |
| LLM | qwen2.5:3b via local Ollama |
| Questions | 10 Arabic questions |
| Curated anchors | 78 across Q1–Q8 |

Q9 and Q10 are document-absence checks and are excluded from the anchor denominator.

## Retrieval experiment

All 50 records completed and passed metadata integrity checks.

| Method | Correct anchor instances retrieved | Coverage |
|---|---:|---:|
| Dense top-5 | 46/78 | 58.97% |
| BM25 top-5 | 61/78 | 78.21% |
| Balanced RRF K=10, top-5 | 62/78 | 79.49% |
| Balanced RRF K=60, top-5 | 53/78 | 67.95% |
| BM25-heavy RRF K=60, top-5 | 55/78 | 70.51% |

### Per-question diagnostic highlights

- Q1: all methods retrieved 6/6 anchors.
- Q2: BM25 and RRF methods retrieved 10/12; Dense retrieved 0/12.
- Q3: Dense 6/13, BM25 7/13, balanced RRF K=10 13/13.
- Q4: Dense 0/7, BM25 7/7, balanced RRF K=10 2/7.
- Q5: Dense 3/9; all RRF variants and BM25 0/9.
- Q6: all methods 13/13.
- Q7: all methods 4/4.
- Q8: all methods 14/14.

This pattern shows query-specific behavior. A global aggregate can hide severe failures on a particular question. RRF K=10's aggregate lead is marginal and is not evidence that it is best for every query.

## Generation experiment

All 30 generation calls completed without execution errors or empty answers.

| Configuration | Calls | Average latency |
|---|---:|---:|
| Baseline Dense top-3 | 10 | 188.67 s |
| Control Dense top-5 | 10 | 133.14 s |
| Candidate balanced RRF K=10 top-5 | 10 | 318.38 s |

The candidate RRF configuration was approximately 1.69× the baseline latency and 2.39× the control latency, based on the observed averages. These are environment-specific measurements.

### Human assessment findings

Human assessment considered the generated answer, reference answer, and retrieved source chunks/pages. The review dimensions were correctness, completeness, grounding, and unsupported claims.

- **Q1:** all three configurations produced the same correct, complete, source-supported answer. Different retrieval rankings did not change the answer.
- **Q2:** Dense top-3 and Dense top-5 produced incorrect layer lists and confused functional with cross-cutting layers. Candidate RRF produced the correct ten functional layers and the two cross-cutting layers, supported by the retrieved architecture passage.
- **Q3:** outputs were partial to varying degrees. The candidate had 13/13 anchor coverage but still did not enumerate all six required inputs precisely. This is a direct example of high retrieval coverage not guaranteeing complete generation.
- **Q4:** Dense retrieval configurations returned camera characteristics or only broad operational terms instead of the requested operational metrics. The candidate output was also off-target/repetitive. The expected metrics include false alarms, miss rate, inference latency, FPS, energy per inference, and thermal-throttling rate.
- **Q5:** outputs varied in their treatment of monitoring, drift, performance regression, calibration, and rollback. Retrieval coverage was weak, and the generated answers did not consistently provide the complete monitoring signals requested.
- **Q6:** the Dense configurations provided stronger key-management coverage. The candidate answer included a misleading thermal-management lead-in despite containing some relevant key-management actions, demonstrating generation contamination.
- **Q7:** all configurations captured the core safety principle, “Loss of Network ≠ Loss of Aircraft,” and the local safety behavior.
- **Q8:** Dense configurations returned the full set of handoffs; the candidate answer was incomplete.
- **Q9–Q10:** all configurations abstained with `مش موجود في المستند`, consistent with the source-document checks.

These are qualitative human findings, not a claim that the LLM's execution status represents correctness. The per-output evidence and persisted interactive review log should be retained alongside this report.

## Absence checks

The extracted report was checked for measured mAP on Jetson, completed field-test flight count, and measured mean flight duration. The document contains related requirements, recommendations, and acceptance criteria, but no actual measurements for those requested outcomes. Abstention is therefore the correct grounded behavior for Q9 and Q10.

## Interpretation

1. BM25 is substantially stronger than Dense top-5 on this technical document, likely because exact terminology, acronyms, and named subsystems matter.
2. Balanced RRF K=10 has the best aggregate coverage, but only by one anchor over BM25; it also fails on Q4 and Q5.
3. RRF K=60 underperformed K=10 on the measured set. The RRF rank constant is distinct from the final output Top-K.
4. Increasing retrieval coverage does not ensure the generator will use evidence accurately or completely.
5. The candidate RRF generation path has a material latency cost and did not consistently improve answer quality.
6. Abstention must be evaluated separately from answer generation and should be rewarded when the source lacks the requested measurement.

## Recommendation

Do not select a universal winner based on aggregate coverage alone. Keep BM25 and balanced RRF K=10 as competing retrieval candidates; evaluate per-query behavior and generation quality before deployment. Add reranking or query-specific retrieval only after testing on a broader, independently annotated Arabic question set. Keep strict grounding and abstention behavior, and report retrieval coverage, human answer quality, and latency as separate dimensions.

## Limitations

- The 78 anchors are curated and are not exhaustive gold labels.
- The question set is small and based on one 53-page document.
- Latency reflects a local Ollama deployment with qwen2.5:3b.
- The findings are diagnostic and do not establish production-level reliability or universal superiority.
