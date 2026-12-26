# AI Document Chat — PDF Evidence Assistant

A local PDF question-answering prototype built for student document search. The current version retrieves exact passages, preserves page citations and abstains when it cannot find sufficiently matching evidence. It is AI-assisted work using established algorithms and pretrained models, not a claim of novel model research or production readiness.

## What works

- Upload up to eight text PDFs in the interface and search one or several selected files, preserving page boundaries. Each upload receives its own opaque document ID and isolated index.
- Hybrid retrieval: stemmed BM25 lexical ranking and MiniLM normalized embeddings in FAISS, combined by reciprocal rank fusion over page-preserving sentence/list-row chunks.
- Exact evidence answers with page and chunk ID, or explicit abstention. The default hybrid mode first uses the conservative lexical evidence selector, then a pinned local MiniLM SQuAD2 reader when it abstains. No generative answer.
- Streamlit document library accepts multiple PDFs, selectable per question, shows filename/page citations and possible numeric differences, avoids redundant indexing and refuses stale selections.
- Bounded, ephemeral storage and tests for same-filename isolation, invalid input, expiration and citation integrity.

See [technical audit, architecture, limitations and interview prompts](docs/TECHNICAL_AUDIT.md).

## Run locally

Python 3.12 is the verified cloud development runtime. Create a virtual environment:

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows: .venv\Scripts\activate
# Optional, CPU-only torch: python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.7.1
python -m pip install -r requirements.txt
python -m uvicorn BACKEND.app:app --host 127.0.0.1 --port 8000
```

In another terminal using the same environment:

```bash
python -m streamlit run FRONTEND/app.py --server.address 127.0.0.1
```

Open the Streamlit URL, upload up to eight text PDFs, select the files to search, ask a question, and inspect filename, page and passage. The hybrid mode downloads the pinned MiniLM embedding weights on first indexing and the pinned deepset MiniLM SQuAD2 model on its first fallback query; after caching, no hosted model API is required. Set `DOCCHAT_ANSWER_MODE=structured` for the faster structure-aware heuristic without the QA reader, or `DOCCHAT_ANSWER_MODE=legacy` to reproduce the previous baseline. The default lexical-only mode remains legacy. For a lightweight mode, install `requirements-audit.txt` and use `DOCCHAT_RETRIEVAL=lexical` before launching the backend (PowerShell: `$env:DOCCHAT_RETRIEVAL="lexical"`). The Streamlit frontend additionally requires Streamlit and requests.

## API

- `POST /index_pdf` multipart field `file`: returns a `document_id`, page count and chunk count.
- `POST /search` JSON `{"document_id":"…","question":"…","top_k":3}`: page-linked ranked passages.
- `POST /ask` same JSON: exact evidence answer with citation or abstention, plus backend latency.
- `POST /ask_many` and `/search_many` JSON `{"document_ids":["…","…"],"question":"…","top_k":5}`: ordered per-document results and filename/page/ID provenance. Comparison flags are narrow possible single-number discrepancies, not general contradiction detection.
- `DELETE /documents/{document_id}`: removes the index.
- `POST /upload_pdf`, `/chunk_text` and `/embed_pdf`: bounded diagnostics from the earlier prototype.

The older clients that requested `/ask` without a document ID must be updated; the supplied UI is compatible.

## Evaluation

```bash
python -m unittest discover -s tests -v
python -m eval.run_evaluation --methods lexical --output eval/lexical_revised_results.json
python -m eval.run_evaluation --methods lexical dense hybrid --output eval/development_revised_results.json
python -m eval.run_evaluation --cases eval/heldout_cases.json --methods lexical dense hybrid --output eval/heldout_results.json
```

The fictional suites generate PDFs from labelled JSON cases. Separate experiments use source-hashed public PDFs, not synthetic documents. The scripts retain per-question outcomes, latency, and source hashes. See [the original evaluation report](docs/EVALUATION.md) and [the structure-aware follow-up benchmark](docs/SECOND_PASS.md). On two new public PDFs (28 frozen questions), correct evidence improved from **6/18 to 11/18**, with **10/10 unsupported questions refused** by both modes; on the earlier fictional suites, 25/35 improved to 31/35, with 14/14 unsupported refused. These small tests do not establish arbitrary document accuracy or absence of hallucinations.

The [multi-PDF feature evaluation](docs/MULTI_PDF.md) used 12 frozen fictional requests (25 selected document-question pairs): hybrid fallback found correct evidence on 13/13 supported pairs, refused all 12 unsupported pairs, and correctly produced or omitted the narrow numeric flag on 12/12 requests. The structured lexical baseline had 10/13 correct evidence, also 12/12 refusals. The 47 tests include selection and filename isolation; the new results do not establish real-world multi-document accuracy.

## Safety and limitations

This is a single-process local prototype, not a public multi-tenant service. No OCR, password-protected PDFs, table understanding or guaranteed multilingual support. Page evidence is exact text, but can still be irrelevant or incomplete. In-memory document IDs expire and are not a replacement for authenticated per-user authorization. Production deployment would require stronger ingress and parser isolation, rate limits, authenticated storage and broader evaluation.

