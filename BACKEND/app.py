from sentence_transformers import SentenceTransformer
from fastapi import FastAPI, UploadFile, File
from pypdf import PdfReader
import os

app = FastAPI()

UPLOAD_FOLDER = "data"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)


# --------------------
# HOME ENDPOINT
# --------------------
@app.get("/")
def home():
    return {"message": "AI Document Chat App Backend is Running!"}


# --------------------
# TEXT CHUNKING FUNCTION
# --------------------
def chunk_text(text, chunk_size=500, overlap=100):
    words = text.split()
    chunks = []
    start = 0

    while start < len(words):
        end = start + chunk_size
        chunk = words[start:end]
        chunks.append(" ".join(chunk))
        start = end - overlap

    return chunks
# Load embedding model (loads once)
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")


from transformers import pipeline

qa_pipeline = pipeline(
    "text2text-generation",
    model="google/flan-t5-base",
    max_length=256
)


def generate_embeddings(chunks):
    return embedding_model.encode(chunks).tolist()

@app.post("/embed_pdf")
async def embed_pdf(file: UploadFile = File(...)):
    file_path = os.path.join(UPLOAD_FOLDER, file.filename)

    with open(file_path, "wb") as buffer:
        buffer.write(await file.read())

    reader = PdfReader(file_path)
    full_text = ""

    for page in reader.pages:
        text = page.extract_text()
        if text:
            full_text += text

    chunks = chunk_text(full_text)

    if not chunks:
        return {"error": "No readable text found in PDF."}

    embeddings = generate_embeddings(chunks)

    return {
        "total_chunks": len(chunks),
        "embedding_dimension": len(embeddings[0]),
        "sample_embedding": embeddings[0][:10]  # preview only
    }


# --------------------
# PDF UPLOAD + CHUNKING
# --------------------
@app.post("/chunk_text")
async def chunk_pdf_text(file: UploadFile = File(...)):
    file_path = os.path.join(UPLOAD_FOLDER, file.filename)

    with open(file_path, "wb") as buffer:
        buffer.write(await file.read())

    reader = PdfReader(file_path)
    full_text = ""

    for page in reader.pages:
        text = page.extract_text()
        if text:
            full_text += text

    chunks = chunk_text(full_text)

    if not chunks:
        return {
            "error": "No readable text found in PDF. This may be a scanned or image-based PDF."
        }

    return {
        "total_chunks": len(chunks),
        "sample_chunk": chunks[0],
        "all_chunks": chunks
    }


# --------------------
# PDF UPLOAD + TEXT EXTRACTION
# --------------------
@app.post("/upload_pdf")
async def upload_pdf(file: UploadFile = File(...)):
    file_path = os.path.join(UPLOAD_FOLDER, file.filename)

    with open(file_path, "wb") as buffer:
        buffer.write(await file.read())

    reader = PdfReader(file_path)
    extracted_text = ""

    for page in reader.pages:
        text = page.extract_text()
        if text:
            extracted_text += text

    if not extracted_text:
        return {
            "error": "No readable text found in PDF."
        }

    return {
        "filename": file.filename,
        "extracted_text": extracted_text[:5000]
    }
import faiss
import numpy as np

vector_store = None
stored_chunks = []


def build_vector_store(embeddings, chunks):
    global vector_store, stored_chunks

    dimension = len(embeddings[0])
    index = faiss.IndexFlatL2(dimension)

    vectors = np.array(embeddings).astype("float32")
    index.add(vectors)

    vector_store = index
    stored_chunks = chunks


def search_similar_chunks(query_embedding, top_k=3):
    query_vector = np.array([query_embedding]).astype("float32")
    distances, indices = vector_store.search(query_vector, top_k)

    return [stored_chunks[i] for i in indices[0]]

@app.post("/index_pdf")
async def index_pdf(file: UploadFile = File(...)):
    file_path = os.path.join(UPLOAD_FOLDER, file.filename)

    with open(file_path, "wb") as buffer:
        buffer.write(await file.read())

    reader = PdfReader(file_path)
    full_text = ""

    for page in reader.pages:
        text = page.extract_text()
        if text:
            full_text += text

    chunks = chunk_text(full_text)

    if not chunks:
        return {"error": "No readable text found."}

    embeddings = generate_embeddings(chunks)
    build_vector_store(embeddings, chunks)

    return {
        "message": "PDF indexed successfully",
        "total_chunks": len(chunks)
    }

from pydantic import BaseModel

class QueryRequest(BaseModel):
    question: str


@app.post("/search")
def search_document(query: QueryRequest):
    if vector_store is None:
        return {"error": "No document indexed yet."}

    query_embedding = embedding_model.encode(query.question).tolist()
    results = search_similar_chunks(query_embedding)

    return {
        "query": query.question,
        "results": results
    }

def build_prompt(context_chunks, question):
    context = "\n".join(context_chunks)
    prompt = f"""
Answer the question using only the context below.

Context:
{context}

Question:
{question}

Answer:
"""
    return prompt

@app.post("/ask")
def ask_document(query: QueryRequest):
    if vector_store is None:
        return {"error": "No document indexed yet."}

    query_embedding = embedding_model.encode(query.question).tolist()
    relevant_chunks = search_similar_chunks(query_embedding, top_k=3)

    prompt = build_prompt(relevant_chunks, query.question)
    response = qa_pipeline(prompt)

    return {
        "question": query.question,
        "answer": response[0]["generated_text"],
        "sources": relevant_chunks
    }
