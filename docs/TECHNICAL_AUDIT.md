# Technical audit: PDF Evidence Assistant

Baseline repository commit: `858fd2b8e5bc83fc5ab82950008a6abb3ad1aa04`. This is an academic local prototype, not a secure production multi-user service. The public code at that commit was older than the portfolio demonstration; the audit does not infer behavior from the demo.

## Motivation and problem

PDFs can be long, and a search result without its source is difficult to verify. The goal is to retrieve relevant passages and provide precise, auditable evidence, refusing when support is insufficient.

## Findings and modifications

| Finding in baseline source | Remedy |
|---|---|
| Upload writes directly using user-controlled filename to a common folder | Parse bounded bytes without writing original files; reject invalid, encrypted, OCR-only and oversized PDFs. |
| Shared global index and chunks are replaced by every upload | Generate unguessable document IDs and keep bounded, expiring in-memory indexes. All search/answer endpoints require a document ID. |
| Page text concatenated without separators; chunks cross page boundaries | Page-specific chunks with page/ordinal metadata and validated overlap. |
| FAISS returns `-1` when fewer than k results; Python negative indexing repeats last chunk | Limit k and reject invalid IDs. |
| Original FLAN generation receives top chunks with no source-grounding validation | Default to exact cited source sentence, with conservative lexical anchor screening. No generated factual claims in default path. |
| Frontend re-indexed every rerun and claimed success regardless of status | Hash uploads, retain ID in per-session state, check status, timeouts and expiry. |
| Models load on import, no lightweight tests or reproducible metrics | Lazy embedding model, explicit lexical-only mode, deterministic synthetic fixtures and CI. |

## Architecture

```mermaid
flowchart TD
    A[Streamlit session] -->|bounded PDF| B[FastAPI index endpoint]
    B --> C[pypdf: page-preserving extraction]
    C --> D[Page chunks + IDs]
    D --> E[BM25 lexical statistics]
    D --> F[MiniLM normalized embeddings]
    F --> G[FAISS flat inner product index]
    E --> H[Ephemeral bounded document store]
    G --> H
    A -->|question + document ID| I[Lookup and retrieval]
    H --> I
    I --> J[Lexical and dense ranks, RRF fusion]
    J --> K[Conservative exact evidence selection]
    K -->|quote, page, chunk ID or abstention| A
```

The implementation is Python, FastAPI, pypdf, NumPy, Sentence-Transformers MiniLM, FAISS, Streamlit and unittest. Algorithms/models are established; the contribution is their integration, data isolation, evidence provenance and the measured evaluation. AI-assisted development is disclosed.

## Known limitations and further work

- Local single-process use, no authentication, authorization or TLS. Opaque document IDs are not a full tenant security design. In-memory indexes expire/restart, and concurrent encoding is serialized.
- Body cap is checked after multipart parsing; production requires ingress quotas and sandboxed PDF parsing before processing untrusted files. No OCR or encrypted PDF support.
- Exact-source quotes are not proof of semantic entailment, answer correctness, or completeness; lexical English-centric matching may fail on paraphrases, negation, numbers and tables. A quote can be irrelevant to a question.
- No long-document/real-world held-out validation, multilingual evaluation, or hosted deployment performance claimed.
- The portfolio browser demo is independently implemented sample retrieval, not a hosted FastAPI service. The repository provides the runnable backend and UI.

## Interview prompts

1. Why normalize dense vectors and use FAISS inner product instead of raw L2 distance?
2. Explain BM25 term frequency and inverse document frequency, and reciprocal rank fusion.
3. What causes the original shared-index bug? How is it tested when filenames match?
4. Why preserve pages at extraction time instead of inferring references after generation?
5. How do Recall@k and MRR differ from answer correctness?
6. Why is a literal quote not sufficient to establish groundedness or correctness?
7. Explain how model errors, scan-only files, index expiry and malformed uploads are handled.
8. What is missing before opening the service to untrusted users? How would you test retrieval on disjoint real documents and measure p95 end-to-end latency?


## Verified runtime

18 regression tests passed in the cloud environment. The hybrid Uvicorn HTTP smoke test returned HTTP 200 and checked same-filename isolation, page-2 citation, an absent question abstention and deletion returning 404. The Streamlit initial render passed via AppTest; live browser file upload interaction and user's Windows setup were not verified in this pass. See [machine-readable smoke results](../eval/http_smoke_results.json) and [measured evaluation](EVALUATION.md).
