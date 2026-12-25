# Reproducible retrieval and answer evaluation

**25 December 2026.** Actual cloud CPU experiments using MiniLM + FAISS and the baseline FLAN-T5-base model. These are small, hand-labelled samples, not a standard leaderboard or an assertion that the system never hallucinates.

## Method

1. Four fictional short PDFs (28 questions, 20 answerable and 8 absent) formed the development set. Each generated PDF was hashed, and the question labels were fixed before the first run.
2. Three different fictional PDFs (21 questions, 15 answerable and 6 absent) formed a disjoint test set, written before evaluating the revised policy. The creator knew the general method, so this is not an independent blinded assessment.
3. An additional **real 72-page public NASA press kit** (January 2021; 130 chunks) was tested with 10 annotated factual questions and 3 explicitly absent questions. The full file was downloaded from [NASA's Mars 2020 landing press kit](https://science.nasa.gov/wp-content/uploads/2024/03/45585_mars_2020_landing_press_kit.pdf), SHA-256 `ebf82bfe195b328c01a173ac27ca2c0f8e1589ad0af534fc674be14dfd4e52e2`. No raw third-party PDF or extracted quotes from it are redistributed in this repo.
4. All retrieval comparisons use the same page-preserving chunks and top-three retrieval budget: BM25 lexical, normalized MiniLM with exact FAISS inner-product index, and reciprocal rank fusion. FLAN reproduces the old answer-generation approach on the same standardized dense retrieval, **not the original unsafe global-index API or exact old chunking**. FLAN uses the prior question/context instruction and deterministic generation, no extra no-answer classifier.
5. The initial extractive policy sometimes selected an unrelated sentence sharing only the subject name. The revised evidence policy uses English Snowball stemming, inverse-frequency weights across retrieved passages, a rare-anchor gate and a conservative coverage threshold. It returns an exact source sentence or abstains. This is an engineering heuristic, not entailment.
6. Recall@1/@3 count answerable questions whose annotated page appears at rank 1/within 3. MRR@3 averages reciprocal rank of the first matching page. Correct extractive answers require the expected factual span and correct cited page; the FLAN baseline is checked for expected span (no page citation generated). For absent questions, only abstention is correct. Literal support indicates an exact cited quotation, not semantic validity. Latency is warm CPU query-only, excluding upload, parsing, network/browser and model startup; baseline development timing occurred during dependency setup, so use the later held-out run when comparing latency.

## Measured results

### Development set: 20 answerable, 8 unsupported

| Method | Page Recall@1 | Page Recall@3 | MRR@3 | Correct answerable | Abstained unsupported | Returned correct / returned |
|---|---:|---:|---:|---:|---:|---:|
| BM25 + revised evidence | 80% | 95% | .867 | 14/20 | 8/8 | 14/14 |
| MiniLM + revised evidence | 95% | 100% | .975 | 14/20 | 8/8 | 14/14 |
| Hybrid + initial evidence | 85% | 100% | .917 | 15/20 | 7/8 | 15/16 |
| **Hybrid + revised evidence** | 85% | 100% | .917 | 14/20 | 8/8 | 14/14 |
| Dense + FLAN-T5 baseline | 95% | 100% | .975 | 18/20 | 0/8 | 18/28 |

### Disjoint fictional test: 15 answerable, 6 unsupported

| Method | Page Recall@1 / @3 | Correct answerable | Abstained unsupported | Returned correct / returned | Warm median query |
|---|---:|---:|---:|---:|---:|
| BM25 + evidence | 100% / 100% | 11/15 | 6/6 | 11/11 | 1.13 ms |
| MiniLM + evidence | 100% / 100% | 11/15 | 6/6 | 11/11 | 17.73 ms |
| **Hybrid + evidence** | 100% / 100% | 11/15 | 6/6 | 11/11 | 16.69 ms |
| Dense + FLAN-T5 baseline | 100% / 100% | 13/15 | 0/6 | 13/21 | 1,065.20 ms |

The generator answered more answerable questions but also returned a response for all 14 absent questions across the two fictional sets. Many generated answers were literal fragments of retrieved context yet answered the wrong question: literal overlap is not semantic grounding. The revised hybrid evidence policy abstained on all 14 unsupported fictional questions, but failed to answer 10 of 35 answerable ones. This is the precision/coverage trade-off, not evidence of universal safety.

### Real public PDF: 10 answerable, 3 unsupported

| Method | Recall@1 / @3 | MRR@3 | Correct answerable | Abstained unsupported | Returned correct / returned | Warm median |
|---|---:|---:|---:|---:|---:|---:|
| BM25 + revised evidence | 90% / 90% | .900 | 6/10 | 3/3 | 6/7 | 7.10 ms |
| MiniLM + revised evidence | 80% / 90% | .850 | 7/10 | 3/3 | 7/8 | 27.53 ms |
| Hybrid + revised evidence | 90% / 90% | .900 | 6/10 | 3/3 | 6/7 | 26.97 ms |

Actual public-PDF indexing took about **12.95 seconds** on the observed CPU environment (model already loaded). Dense did better on answer correctness here; hybrid did not dominate. Hybrid retrieved a correct source page for 9/10 questions but answered only 6/10 correctly. It also returned one **wrong but literally cited** answer (N6) and missed the labelled Ingenuity weight page (N3). This exposes important real-document weaknesses: bullet/sentence boundaries, relation matching and paraphrase coverage. No human semantic grading beyond the labelled expected spans/pages and no broad generalization.

## Reproduce and inspect

```bash
python -m unittest discover -s tests -v
python -m eval.run_evaluation --policy initial --methods lexical dense hybrid --flan-model google/flan-t5-base --output eval/development_results.json
python -m eval.run_evaluation --methods lexical dense hybrid --output eval/development_revised_results.json
python -m eval.run_evaluation --cases eval/heldout_cases.json --methods lexical dense hybrid --flan-model google/flan-t5-base --output eval/heldout_results.json
# Download the NASA PDF from the source above; the evaluator refuses a different hash.
python -m eval.run_public_pdf --pdf benchmark_runs/nasa-mars-2020-press-kit.pdf --output eval/nasa_results.json
python -m eval.http_smoke --mode hybrid --output eval/http_smoke_results.json
```

- [Initial development results](../eval/development_results.json), [revised development](../eval/development_revised_results.json), [disjoint test](../eval/heldout_results.json), [real PDF cases](../eval/nasa_cases.json), [real PDF results](../eval/nasa_results.json).
- Models: [MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`; [FLAN-T5-base](https://huggingface.co/google/flan-t5-base) revision `7bcac572ce56db69c1ea7c8af255c5d7c9672fc2`. CPU torch 2.7.1+cpu, Sentence-Transformers 4.1.0, FAISS 1.11.0, Transformers 4.52.4; torch threads = 2 for timed runs. Weights not committed.
- Future work: document-level blinded test sets, human-scored entailment, answer span/ranking and numeric question handling; measure p50/p95 HTTP latency and throughput under load. Do not lower the abstention threshold based on this public test without a separate unseen evaluation.
