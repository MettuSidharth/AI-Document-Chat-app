import io
import os
from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from threading import Lock
from uuid import uuid4

import faiss
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field
from pypdf import PdfReader
from pypdf.errors import PdfReadError
from sklearn.feature_extraction.text import TfidfVectorizer

MAX_UPLOAD = 10 * 1024 * 1024
MAX_PAGES = 100
MAX_PASSAGES = 400
MAX_DOCUMENTS = 12
THRESHOLDS = {"lexical": 0.15, "semantic": 0.38}
app = FastAPI(title="PDF Evidence Assistant")


@dataclass(frozen=True)
class Passage:
    page: int
    text: str


@dataclass(frozen=True)
class Document:
    filename: str
    passages: tuple[Passage, ...]
    index: object
    mode: str
    vectorizer: TfidfVectorizer | None = None


class QueryRequest(BaseModel):
    document_id: str = Field(min_length=32, max_length=32, pattern=r"^[a-f0-9]+$")
    question: str = Field(min_length=2, max_length=600)


_documents: OrderedDict[str, Document] = OrderedDict()
_document_lock = Lock()
_embedding_lock = Lock()


def read_pdf(file: UploadFile) -> tuple[str, list[tuple[int, str]]]:
    filename = Path((file.filename or "upload.pdf").replace("\\", "/")).name
    if Path(filename).suffix.lower() != ".pdf":
        raise HTTPException(415, "Upload a PDF file.")
    data = file.file.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "The PDF exceeds the 10 MiB demo limit.")
    if not data.startswith(b"%PDF-"):
        raise HTTPException(415, "The file does not have a PDF header.")
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            raise HTTPException(422, "Encrypted PDFs are not supported.")
        if len(reader.pages) > MAX_PAGES:
            raise HTTPException(413, "The PDF exceeds the 100-page demo limit.")
        pages = []
        for number, page in enumerate(reader.pages, 1):
            text = (page.extract_text() or "").strip()
            if text:
                pages.append((number, text))
    except (PdfReadError, ValueError, RecursionError, EOFError) as exc:
        raise HTTPException(422, "Could not read this PDF.") from exc
    if not pages:
        raise HTTPException(422, "No selectable text was found. Scanned PDFs need OCR first.")
    return filename, pages


def page_passages(pages: list[tuple[int, str]]) -> tuple[Passage, ...]:
    passages = []
    for page, text in pages:
        words = text.split()
        for start in range(0, len(words), 100):
            passage = " ".join(words[start : start + 120])
            passages.append(Passage(page, passage))
            if len(passages) > MAX_PASSAGES:
                raise HTTPException(413, "This PDF produced too many passages for the local demo.")
            if start + 120 >= len(words):
                break
    return tuple(passages)


@lru_cache(maxsize=1)
def semantic_model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(
        os.getenv("DOCCHAT_MODEL", "sentence-transformers/all-MiniLM-L6-v2"), device="cpu",
    )


def encode_semantic(texts: list[str]) -> np.ndarray:
    try:
        with _embedding_lock:
            vectors = semantic_model().encode(texts, normalize_embeddings=True)
    except (ImportError, OSError, RuntimeError) as exc:
        raise HTTPException(503, "Semantic embeddings are unavailable. Use lexical mode or install the model.") from exc
    return np.ascontiguousarray(vectors, dtype="float32")


def index_document(filename: str, passages: tuple[Passage, ...]) -> Document:
    mode = os.getenv("DOCCHAT_RETRIEVER", "lexical")
    texts = [item.text for item in passages]
    vectorizer = None
    if mode == "semantic":
        vectors = encode_semantic(texts)
    elif mode == "lexical":
        vectorizer = TfidfVectorizer(
            max_features=2048, ngram_range=(1, 2), stop_words="english",
            token_pattern=r"(?u)\b\w+\b", dtype=np.float32,
        )
        try:
            vectors = vectorizer.fit_transform(texts).toarray()
        except ValueError as exc:
            raise HTTPException(422, "The PDF does not contain enough indexable text.") from exc
    else:
        raise HTTPException(503, "DOCCHAT_RETRIEVER must be lexical or semantic.")
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(np.ascontiguousarray(vectors, dtype="float32"))
    return Document(filename, passages, index, mode, vectorizer)


def retrieve(doc: Document, question: str) -> list[dict]:
    if doc.vectorizer is None:
        query = encode_semantic([question])
    else:
        query = doc.vectorizer.transform([question]).toarray()
    scores, ids = doc.index.search(np.ascontiguousarray(query, dtype="float32"), min(3, len(doc.passages)))
    return [
        {"page": doc.passages[index].page, "quote": doc.passages[index].text, "score": round(float(score), 3)}
        for score, index in zip(scores[0], ids[0])
        if 0 <= index < len(doc.passages) and np.isfinite(score) and score >= THRESHOLDS[doc.mode]
    ]


def question_and_sources(query: QueryRequest) -> tuple[Document, str, list[dict]]:
    question = " ".join(query.question.split())
    if len(question) < 2:
        raise HTTPException(422, "Enter a question.")
    with _document_lock:
        doc = _documents.get(query.document_id)
        if doc is not None:
            _documents.move_to_end(query.document_id)
    if doc is None:
        raise HTTPException(404, "This document is no longer indexed. Index it again.")
    return doc, question, retrieve(doc, question)


@app.get("/")
def home():
    return {"message": "PDF Evidence Assistant is running"}


@app.post("/upload_pdf")
def upload_pdf(file: UploadFile = File(...)):
    filename, pages = read_pdf(file)
    return {"filename": filename, "extracted_text": "\n\n".join(text for _, text in pages)[:5000]}


@app.post("/chunk_text")
def chunk_text(file: UploadFile = File(...)):
    _, pages = read_pdf(file)
    chunks = [passage.text for passage in page_passages(pages)]
    return {"total_chunks": len(chunks), "sample_chunk": chunks[0], "all_chunks": chunks}


@app.post("/embed_pdf")
def embed_pdf(file: UploadFile = File(...)):
    _, pages = read_pdf(file)
    passages = page_passages(pages)
    vectors = encode_semantic([passage.text for passage in passages])
    return {
        "total_chunks": len(passages), "embedding_dimension": vectors.shape[1],
        "sample_embedding": vectors[0, :10].tolist(),
    }


@app.post("/index_pdf")
def index_pdf(file: UploadFile = File(...)):
    filename, pages = read_pdf(file)
    passages = page_passages(pages)
    doc = index_document(filename, passages)
    document_id = uuid4().hex
    with _document_lock:
        _documents[document_id] = doc
        if len(_documents) > MAX_DOCUMENTS:
            _documents.popitem(last=False)
    return {
        "document_id": document_id, "filename": filename,
        "total_chunks": len(passages), "retriever": doc.mode,
    }


@app.post("/search")
def search_document(query: QueryRequest):
    doc, question, sources = question_and_sources(query)
    return {"query": question, "filename": doc.filename, "sources": sources, "retriever": doc.mode}


@app.post("/ask")
def ask_document(query: QueryRequest):
    doc, question, sources = question_and_sources(query)
    return {
        "question": question, "filename": doc.filename, "retriever": doc.mode,
        "status": "evidence_found" if sources else "insufficient_evidence",
        "answer": sources[0]["quote"] if sources else "I couldn't find supporting text in this PDF.",
        "sources": sources,
    }
