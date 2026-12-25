# AI Document Chat — PDF Evidence Assistant

A local PDF question-answering prototype built for student document search. The current version retrieves exact passages, preserves page citations and abstains when it cannot find sufficiently matching evidence. It is AI-assisted work using established algorithms and pretrained models, not a claim of novel model research or production readiness.

## What works

- Upload text PDFs, preserving page boundaries. Each upload receives its own opaque document ID and isolated index.
- Hybrid retrieval: BM25 lexical ranking and MiniLM normalized embeddings in a FAISS flat inner-product index, combined by reciprocal rank fusion.
- Exact evidence answers with page and chunk ID, or explicit abstention. No generative answer by default.
- Streamlit UI checks the backend response, avoids indexing the same PDF on every rerun and refuses stale document IDs.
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

Open the Streamlit URL, upload a text PDF, ask a question, and inspect the cited page and passage. The hybrid mode downloads the official MiniLM weights on first use; after caching, no hosted model API is required. For a lightweight mode, install `requirements-audit.txt` and use `DOCCHAT_RETRIEVAL=lexical` before launching the backend (PowerShell: `$env:DOCCHAT_RETRIEVAL="lexical"`). The Streamlit frontend additionally requires Streamlit and requests.

## API

- `POST /index_pdf` multipart field `file`: returns a `document_id`, page count and chunk count.
- `POST /search` JSON `{"document_id":"…","question":"…","top_k":3}`: page-linked ranked passages.
- `POST /ask` same JSON: exact evidence answer with citation or abstention, plus backend latency.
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

All evaluation documents are generated from fictional labelled JSON cases; the scripts retain per-question outcomes, latency, and source hashes. They do not establish accuracy on arbitrary real-world PDFs. Actual MiniLM/FLAN-T5 comparisons, 49 fictional questions and the real 72-page NASA PDF experiment are documented in [the evaluation report](docs/EVALUATION.md).

## Safety and limitations

This is a single-process local prototype, not a public multi-tenant service. No OCR, password-protected PDFs, table understanding or guaranteed multilingual support. Page evidence is exact text, but can still be irrelevant or incomplete. In-memory document IDs expire and are not a replacement for authenticated per-user authorization. Production deployment would require stronger ingress and parser isolation, rate limits, authenticated storage and broader evaluation.

