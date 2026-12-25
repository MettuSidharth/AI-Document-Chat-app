"""Local PDF assistant API. No persistent raw uploads or cross-document global index."""
from __future__ import annotations
from collections import OrderedDict
from threading import RLock
import os
import time
from uuid import uuid4
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel, Field
from .retrieval import (DocumentIndex,DenseEmbedder,extract_pdf,chunk_pages,
                        answer_from_evidence,InvalidPDF,MAX_BYTES)
app=FastAPI(title="PDF Evidence Assistant",version="2.0")
MAX_DOCUMENTS=12
TTL_SECONDS=3600
store=OrderedDict()
lock=RLock()
embedder=None

def get_embedder():
    global embedder
    if os.getenv("DOCCHAT_RETRIEVAL","hybrid")=="lexical":return None
    with lock:
        if embedder is None:embedder=DenseEmbedder()
        return embedder

def purge():
    now=time.monotonic()
    for key,(_,created) in list(store.items()):
        if now-created>=TTL_SECONDS:store.pop(key,None)

def lookup(doc_id):
    with lock:
        purge()
        if doc_id not in store:raise HTTPException(404,"Document not found or expired. Upload it again.")
        store.move_to_end(doc_id)
        return store[doc_id][0]

def read_upload(file):
    try:
        data=file.file.read(MAX_BYTES+1)
        return extract_pdf(data)
    except InvalidPDF as err:raise HTTPException(422,str(err)) from err
    finally:file.file.close()

@app.get("/")
def home():return {"message":"PDF Evidence Assistant", "retrieval":os.getenv("DOCCHAT_RETRIEVAL","hybrid"),"answer_mode":"extractive evidence","storage":"ephemeral in-memory"}

@app.post("/index_pdf")
def index_pdf(file:UploadFile=File(...)):
    pages=read_upload(file)
    try:chunks=chunk_pages(pages)
    except InvalidPDF as err:raise HTTPException(422,str(err)) from err
    try:
        with lock:idx=DocumentIndex(chunks,get_embedder())
    except Exception as err:raise HTTPException(503,"Retrieval model unavailable. Check local model setup or explicitly select lexical mode.") from err
    doc_id=uuid4().hex
    with lock:
        purge()
        while len(store)>=MAX_DOCUMENTS:store.popitem(last=False)
        store[doc_id]=(idx,time.monotonic())
    return {"document_id":doc_id,"total_chunks":len(chunks),"pages":len(pages),"retrieval":"hybrid" if idx.dense is not None else "lexical"}

class QueryRequest(BaseModel):
    document_id:str=Field(min_length=32,max_length=32,pattern=r"^[0-9a-f]+$")
    question:str=Field(min_length=2,max_length=500)
    top_k:int=Field(default=3,ge=1,le=10)

def retrieve(query):
    question=query.question.strip()
    if len(question)<2:raise HTTPException(422,"Question must contain text.")
    index=lookup(query.document_id)
    # Prevent simultaneous model inference on a shared CPU model.
    with lock:results=index.rank(question,query.top_k)
    return question,results

@app.post("/search")
def search_document(query:QueryRequest):
    q,result=retrieve(query)
    return {"query":q,"results":result}

@app.post("/ask")
def ask_document(query:QueryRequest):
    start=time.perf_counter()
    q,result=retrieve(query)
    return {"question":q,**answer_from_evidence(q,result),"latency_ms":round((time.perf_counter()-start)*1000,3)}

@app.delete("/documents/{doc_id}")
def remove_document(doc_id:str):
    with lock:
        if store.pop(doc_id,None) is None:raise HTTPException(404,"Document not found.")
    return {"deleted":True}

@app.post("/upload_pdf")
def upload_pdf(file:UploadFile=File(...)):
    pages=read_upload(file)
    return {"filename":"Uploaded PDF","extracted_text":"\n".join(t for _,t in pages)[:5000],"pages":len(pages)}

@app.post("/chunk_text")
def chunk_pdf_text(file:UploadFile=File(...)):
    try:chunks=chunk_pages(read_upload(file))
    except InvalidPDF as err:raise HTTPException(422,str(err)) from err
    return {"total_chunks":len(chunks),"sample_chunk":chunks[0].text,
            "all_chunks":[{"page":c.page,"text":c.text} for c in chunks]}

@app.post("/embed_pdf")
def embed_pdf(file:UploadFile=File(...)):
    try:chunks=chunk_pages(read_upload(file))
    except InvalidPDF as err:raise HTTPException(422,str(err)) from err
    try:
        with lock:
            model=get_embedder()
            if model is None:raise ValueError("lexical only")
            vector=model.encode([chunks[0].text])[0]
    except Exception as err:raise HTTPException(503,"Dense embeddings unavailable.") from err
    return {"total_chunks":len(chunks),"embedding_dimension":len(vector),"sample_embedding":vector[:10].tolist()}
