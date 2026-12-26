# Second pass: measure answer selection, not just retrieval

## Problem and engineering decisions

The earlier real NASA PDF diagnostic recorded 6/10 correctly supported answers. Page retrieval was already 90%; one retrieved-page answer chose the wrong historical mission row, while two answerable cases abstained despite the correct page being first. A page citation alone is not an entailment guarantee.

The implementation preserves paragraph/list boundaries in extracted text rather than flattening each page. It joins ordinary line wraps and line-end hyphenation, retains factual rows and bullets where detectable, and avoids splitting common abbreviations (e.g. a.m., U.S.). It indexes bounded sentence/row chunks per PDF page with stemmed BM25 + the same pinned MiniLM embedding model, fused by reciprocal rank. For questions where the conservative rare-anchor selector abstains, an explicitly local SQuAD2 extractive reader scores candidate spans against each window's null span. It uses only contiguous context tokens, requires margin ≥8 and topical overlap in the surrounding literal evidence unit, and returns that exact normalized quote plus the selected span. It abstains when no candidate qualifies. Margin is not a calibrated probability and overlap is not semantic entailment.

```mermaid
flowchart LR
  A[Text PDF] --> B[Page-aware structured extraction]
  B --> C[Bounded sentence and row chunks]
  C --> D[Stemmed BM25]
  C --> E[MiniLM FAISS]
  D --> F[RRF rank top 5]
  E --> F
  Q[Question] --> F
  F --> G[Rare-anchor quote selector]
  G -->|accepted| H[Literal quote and page citation]
  G -->|abstained| I[Local SQuAD2 reader and null margin]
  I -->|margin and topical overlap| H
  I -->|insufficient evidence| J[Explicit abstention]
```

The old flattening implementation remains available as `DOCCHAT_ANSWER_MODE=legacy`. The structure-only mode avoids a second model (`structured`). The hybrid default is `span_fallback` because it improved this evaluation without increasing unsupported answers; a lexical-only installation retains its old default. No API keys or paid inference are used. The UI labels the answer mode and shows the model-selected span when fallback is used. Document IDs and storage remain isolated and ephemeral.

## Evaluation protocol

- NASA 72-page press kit: pre-existing diagnostic / development set, not a new holdout. Raw span-only QA returned short spans that missed the strict labelled evidence criterion. Contextual quote selection was developed on this dataset. Margins 2, 5 and 8 were evaluated; all tied, so freeze the conservative threshold 8 before running the new test.
- Fresh test: 48-page NIST AI RMF 1.0 and 2-page National Weather Service hurricane flyer, 18 answerable and 10 near-miss or absent questions. Hand labels and SHA-256 manifest were frozen before candidate inference; see [manifest](../eval/public_holdout_v2.json) and [protocol](../eval/structured_protocol.json). The Europa Clipper press kit exceeded the app's existing 15 MiB limit and was excluded rather than silently changing that limit. No raw source PDFs redistributed.
- Correct evidence = returned literal normalized quote containing an accepted answer span AND page number. This is a deliberately bounded string/page score, not a human semantic correctness or exact predicted-span score. Unsupported = must abstain. Report false returned answers separately. Latencies are warm local CPU query times, not browser, ingest, cold startup, or production measurements; fallback timing excludes the reader on heuristic hits. Contextual model timing includes heuristic selection overhead. One run per method.
- The same earlier 28 development and 21 fictional holdout cases were re-run without changing labels.
- Models: [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41; [deepset/minilm-uncased-squad2](https://huggingface.co/deepset/minilm-uncased-squad2) revision 934656cdda79824eabf503ed56e15c01ddbdbe3f (CC BY 4.0, Pal et al., SQuAD2); no model weights checked into repository. CPU PyTorch 2.7.1, Transformers 4.52.4, two threads.

## Results

| Dataset | Legacy hybrid 3 | Structured hybrid 5 | Contextual QA 8 | Structured + fallback 8 | Fallback unsupported abstentions |
|---|---:|---:|---:|---:|---:|
| NASA **development** | 6/10 | 8/10 | 9/10 | 10/10 | 3/3 |
| New public PDF test | 6/18 | 7/18 | 11/18 | 11/18 | 10/10 |
| Fictional development | 14/20 | 14/20 | 16/20 | 17/20 | 8/8 |
| Fictional holdout | 11/15 | 11/15 | 13/15 | 14/15 | 6/6 |

On the new public documents, the fallback returned 11 quotes, all passed the labelled page/span check; it abstained on 7 answerable and 10 unsupported queries. This is **61.1% answerable coverage**, not 100% accuracy. Legacy had 6 correct returns and abstained on the other 12 answerable queries. Page recall@3 remained 17/18; most residual errors are answer selection/refusal. NIST 7/10; NWS 4/8. Warm median total query time: legacy 33.928 ms, structured 48.947 ms, contextual QA 980.145 ms, fallback 870.181 ms. On fictional holdout, fallback 45.728 ms versus legacy 19.036 ms. The substantial public-PDF latency cost is why the faster structure-only mode is exposed. All methods abstained on all 10 new unsupported questions; small labelled sets cannot prove robustness to adversarial inputs or arbitrary PDFs.

Artifacts: [NASA structured diagnostic](../eval/structured_nasa_development.json), [raw span diagnostic](../eval/span_nasa_development.json), [new public test](../eval/structured_public_holdout.json), [fictional development](../eval/structured_fictional_dev.json), [fictional holdout](../eval/structured_fictional_holdout.json).

31 deterministic regression tests passed, including row boundaries, quote integrity, context-token masking, negative null margin, API mode selection, and fail-closed QA unavailability. A [real-model API smoke test](../eval/structured_api_smoke.json) indexed the NASA PDF, verified the launch and historical mission queries plus one refusal, deleted the index and confirmed later lookup returned 404. It used FastAPI TestClient, not a separate network server.

## Reproduce

Create the Python environment described in the README. Download original source files into a local, ignored `benchmark_runs/` directory named `nasa.pdf`, `nist.pdf`, and `hurricane.pdf`. Their URLs and SHA-256 checks are stored in the corresponding labels; the runner refuses a different PDF. Models download on first access, then work offline.

```bash
python -m unittest discover -s tests -v
python -m eval.structured_api_smoke --pdf benchmark_runs/nasa.pdf --output benchmark_runs/api_smoke.json
python -m eval.run_span_comparison --cases eval/nasa_cases.json --pdf-root benchmark_runs --threshold -2 0 1 2 3 5 --output benchmark_runs/raw_span_dev.json
python -m eval.run_structured_comparison --cases eval/nasa_cases.json --pdf-root benchmark_runs --threshold 2 5 8 --output benchmark_runs/nasa_dev.json
python -m eval.run_structured_comparison --cases eval/public_holdout_v2.json --pdf-root benchmark_runs --threshold 8 --output benchmark_runs/public_test.json
python -m eval.run_structured_comparison --cases eval/cases.json --pdf-root benchmark_runs --threshold 8 --output benchmark_runs/fictional_dev.json
python -m eval.run_structured_comparison --cases eval/heldout_cases.json --pdf-root benchmark_runs --threshold 8 --output benchmark_runs/fictional_test.json
```

## Limitations and interview questions

PDF reading order, headings, multicolumns and tables remain imperfect; no OCR or robust multilingual extraction. The reader was pretrained, not trained here; question domain shift and negation can produce confidently incorrect spans. Alignment with the selected context quote is checked, but exact citation is not entailment. These are small manually authored sets, one evaluation run and one CPU. No production security or throughput claims. Before deployment to multiple users, add authenticated tenant isolation, rate limits, parser isolation, and load tests.

- Why does a correct page not guarantee a correct answer? Explain which errors on the NASA diagnostic were retrieval vs answer selection.
- Explain BM25 term frequency/IDF, stemming, reciprocal rank fusion and why top-five retrieval increases cost and sometimes coverage.
- Explain the null score and why a margin threshold does not guarantee truthfulness.
- Why keep the fast heuristic when a local reader can improve coverage?
- How would you construct hard negative queries and a fresh document-disjoint benchmark?
- Explain one personally reproduced failure and a meaningful modification; this upgrade was AI-assisted, not independent model research.
