# Multi-PDF evidence search (26 December 2026)

## Problem
Students and researchers often need the same fact from several files. A global merged index risks losing provenance, and scores from independent BM25 collections are not comparable. The previous interface uploaded one PDF at a time and `/ask` required a single ID.

## Implementation
The Streamlit library accepts up to eight distinct text PDFs. Each file is indexed separately via `/index_pdf` and receives a random opaque identifier, sanitized display filename, page count, and chunk count. File identity in the frontend is filename plus SHA-256 of bytes (identical same-name copies are deduplicated); distinct files with the same name remain distinct. Checkboxes determine exactly which files to search. Removal deletes the index best-effort; expiration still applies. No raw uploads are persisted by this backend.

```mermaid
flowchart LR
  U[Upload several PDFs] --> A[Independent IDs and page-preserving indexes]
  A --> S[Select up to 8 IDs]
  S --> V[Validate entire selection and expiry]
  V --> R[Rank each selected index independently]
  R --> E[Exact evidence or abstention per PDF]
  E --> C[Filename, document ID, page, chunk and quote]
  E --> D[Conservative possible numeric difference flag]
```

`POST /ask_many` and `POST /search_many` accept `{"document_ids":["<id1>","<id2>"],"question":"What is the inspection fee?","top_k":5}`. The response has ordered groups per selected PDF, not a global ranking. Each citation carries its immutable document ID and display filename, page, chunk, and literal normalized quote. The selected IDs must be unique and valid; a missing or expired one returns 404 before retrieving any group. At most eight per query and up to 12 ephemeral indexes server-wide (existing one-hour TTL); `top_k` is applied **per PDF**, not globally. The old `/ask` and `/search` endpoints keep their original contracts. Each index retains its original answer mode. A missing local QA reader fails closed rather than quietly dropping documents.

The comparison signal is deliberately narrow: when two exact normalized source sentences have the same words and exactly one differing numeric expression, the UI marks a **possible numeric difference**. It includes both source citations; it doesn't claim that the data contradicts in the same temporal/contextual scope, convert units, resolve disagreement, or combine answers into a generated narrative. Different wording receives separate evidence cards, not a confident contradiction label.

## Reproducible evaluation

```bash
python -m unittest discover -s tests -v
python -m eval.run_multi_document --mode structured --retrieval lexical --output eval/multi_document_lexical_results.json
python -m eval.run_multi_document --mode span_fallback --retrieval hybrid --output eval/multi_document_hybrid_results.json
python -m eval.multi_ui_smoke
```

The fictional four-document suite was frozen before model inference (SHA-256 `9e5ee44ec52d18675f1699607a13a7353e5d1b501fe0ffc1662e28f5ff7098a2`). Twelve requests cover 25 document-question pairs, including duplicate filenames, selecting one or several PDFs, a deliberately unselected distractor, missing answers, identical values and differing fees or deadlines. Correct evidence requires the labelled page and expected phrase inside the returned quote; refusal requires no cited evidence. Actual FastAPI TestClient upload and query, cached pinned MiniLM and SQuAD2 models, CPU, one warm-up query. Synthetic PDFs aren't real-world accuracy evidence.

| Mode | Correct evidence | Unsupported refused | Difference-flag outcomes | Median backend request |
|---|---:|---:|---:|---:|
| Structure only (lexical) | 10/13 | 12/12 | 12/12 | 7.084 ms |
| Hybrid + extractive fallback | 13/13 | 12/12 | 12/12 | 189.836 ms |

Three requests were labelled as possible numeric differences. Both modes produced those three flags and no others on this suite. The latency is a single warmed measurement over varying selection sizes; it does not include indexing, networking, frontend rendering, or model downloads. The lexical baseline missed three supported pairs; hybrid answered these. No tuning on these cases. All 47 automated regressions passed. The UI smoke uses Streamlit AppTest with synthetic injected UploadedFile objects and actual API calls; it specifically verifies selection, source cards, removal and index reuse, not the browser's native upload dialog.

## Remaining limits
- Independent review is intentionally not multi-hop reasoning, summarization, semantic comparison or general contradiction detection; only one best passage per selected document is returned. Failure to find evidence in a PDF does not mean the fact is absent.
- Multiple file retrieval costs time roughly proportional to the selected indexes; eight per query is a bounded prototype limit. The structure-only mode is faster. Large-file and OCR limits are unchanged (15 MiB, 250 pages per PDF).
- This is a local single-process prototype. IDs are capabilities, not authenticated user isolation; do not expose the server as a public multi-tenant service. Raw document data stays in local memory except model downloads and explicitly configured remote backend URL.
- Exact normalized sentences may omit context or pick the wrong fact. The prior public-PDF benchmark remains the appropriate real-PDF evidence, with 11/18 supported correctly and 10/10 unsupported refused, not a blanket accuracy claim.

## Interview questions
1. Why can't you directly compare BM25 scores from two independent document collections? How could you construct a global ranking while retaining provenance?
2. Why is a random ID necessary even when filenames differ? How does selection validation avoid partial results?
3. What is the distinction between an evidence retrieval result, a numerical discrepancy, and a genuine contradiction?
4. How would you evaluate multi-hop questions, citations across multiple sources, and conflict resolution without fabricating results?
