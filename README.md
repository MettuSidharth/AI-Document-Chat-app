# PDF Evidence Assistant

Ask a question about a text-based PDF and find the original passage and page
number. The app returns an extract from the PDF, not a generated answer.

## Run locally

Requires Python 3.11 or 3.12. From the repository root:

```sh
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m uvicorn BACKEND.app:app --host 127.0.0.1 --port 8000
```

In a second terminal with the same environment:

```sh
python -m streamlit run FRONTEND/app.py --server.address 127.0.0.1
```

Open the local Streamlit URL. Choose a PDF, click **Index PDF**, and try a
question you can verify against its original text.

## How retrieval works

1. pypdf extracts selectable text. Passages never cross page boundaries.
2. FastAPI creates a distinct, random document ID and a separate FAISS index
   for each upload, even when two PDFs have the same name.
3. Default lexical retrieval ranks by normalized TF-IDF similarity. Optional
   semantic mode instead uses normalized MiniLM embeddings. Both modes omit
   passages below a fixed similarity threshold.
4. Streamlit displays verbatim retrieved text with its 1-based PDF page number
   and clears old answers when the file changes.

Default mode needs no API key or model download. To try the optional semantic
retriever, install `requirements-semantic.txt`, set
`DOCCHAT_RETRIEVER=semantic` in the backend environment, and restart it.
The first semantic request downloads MiniLM unless it is already cached.
Use `DOCCHAT_MODEL` to select an existing compatible model or local path.

These are retrieval scores, not calibrated confidence. Matching words or
embedding similarity do not prove that a passage answers the question. Scanned
PDFs require OCR first. The app is a localhost demo, not authenticated hosting:
document IDs scope lookups but are not a substitute for user authentication.
PDF text indexes are held in memory, with up to 12 indexed documents, and are
cleared when the backend restarts. Limits: 10 MiB, 100 pages, and 400 passages per PDF.

## Test

```sh
python -m pip install -r requirements-dev.txt
python -m unittest discover -s tests -v
```
