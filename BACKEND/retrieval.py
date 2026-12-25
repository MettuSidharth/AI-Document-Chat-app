"""Page-preserving retrieval and conservative grounded evidence selection."""
from __future__ import annotations
from dataclasses import dataclass
import math
import re
from collections import Counter
from io import BytesIO
from typing import Protocol
import numpy as np
from pypdf import PdfReader

STOP = set("a an the and or of to in on at for from by with as is are was were be been being what which who whom whose when where why how does do did can could should would will shall tell me please give find name list explain about document pdf it its this that these those my your their there any has have had much many according mentioned state stated says say".split())
MAX_BYTES=15*1024*1024
MAX_PAGES=250
MAX_CHUNKS=1500
MAX_WORDS=180

def tokens(text):
    return [w for w in re.findall(r"[a-z0-9]+",text.lower()) if w not in STOP]

def terms(text):
    # Conservative plural normalization. Avoid stemming names, dates and units.
    return [w[:-1] if len(w)>4 and w.endswith("s") and not w.endswith(("ss","us","is")) else w for w in tokens(text)]

@dataclass(frozen=True)
class Chunk:
    page:int
    ordinal:int
    text:str

class InvalidPDF(ValueError): pass

def extract_pdf(data:bytes):
    if not data or len(data)>MAX_BYTES or not data.startswith(b"%PDF-"):
        raise InvalidPDF("Expected a PDF up to 15 MiB.")
    try:
        reader=PdfReader(BytesIO(data))
        if reader.is_encrypted:
            raise InvalidPDF("Password-protected PDF is unsupported.")
        if len(reader.pages)>MAX_PAGES:
            raise InvalidPDF("PDF exceeds the 250-page limit.")
        pages=[(i+1," ".join((page.extract_text() or "").split())) for i,page in enumerate(reader.pages)]
    except InvalidPDF: raise
    except Exception as exc: raise InvalidPDF("PDF could not be parsed.") from exc
    if not any(t for _,t in pages):
        raise InvalidPDF("No extractable text. OCR/scanned PDFs are not supported.")
    return pages

def chunk_pages(pages,chunk_size=MAX_WORDS,overlap=30):
    if not 0<=overlap<chunk_size: raise ValueError("Require 0 <= overlap < chunk size.")
    chunks=[]
    for page,text in pages:
        words=text.split()
        start=0
        while start<len(words):
            end=min(len(words),start+chunk_size)
            chunks.append(Chunk(page,len(chunks)," ".join(words[start:end])))
            if len(chunks)>MAX_CHUNKS: raise InvalidPDF("Document exceeds the chunk limit.")
            if end==len(words): break
            start=end-overlap
    return chunks

class Embedder(Protocol):
    def encode(self,texts:list[str]): ...

MINILM_REVISION="1110a243fdf4706b3f48f1d95db1a4f5529b4d41"

class DenseEmbedder:
    def __init__(self,model_name="sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer
        self.model=SentenceTransformer(model_name, device="cpu",trust_remote_code=False,revision=MINILM_REVISION if model_name=="sentence-transformers/all-MiniLM-L6-v2" else None)
    def encode(self,texts):
        return self.model.encode(texts,normalize_embeddings=True,show_progress_bar=False)

class DocumentIndex:
    def __init__(self,chunks,embedder=None):
        if not chunks: raise ValueError("At least one chunk is required.")
        self.chunks=tuple(chunks)
        self.embedder=embedder
        self.counts=[Counter(terms(c.text)) for c in self.chunks]
        self.lengths=np.array([sum(x.values()) for x in self.counts],dtype=float)
        self.avg_length=max(float(self.lengths.mean()),1.)
        self.df=Counter(w for c in self.counts for w in c)
        self.dense=None
        if embedder is not None:
            import faiss
            vectors=np.asarray(embedder.encode([c.text for c in chunks]),dtype=np.float32)
            if vectors.ndim!=2 or vectors.shape[0]!=len(chunks) or not np.isfinite(vectors).all():
                raise ValueError("Invalid embeddings")
            self.dense=faiss.IndexFlatIP(vectors.shape[1]);self.dense.add(np.ascontiguousarray(vectors))
    def lexical_scores(self,question):
        query=set(terms(question));n=len(self.chunks)
        out=np.zeros(n)
        for w in query:
            df=self.df[w]
            if not df:continue
            idf=math.log(1+(n-df+.5)/(df+.5))
            for i,counts in enumerate(self.counts):
                f=counts[w]
                if f:out[i]+=idf*f*2.2/(f+1.2*(.25+.75*self.lengths[i]/self.avg_length))
        return out
    def rank(self,question,k=3,method="hybrid"):
        n=len(self.chunks);k=max(1,min(k,n))
        lex=self.lexical_scores(question)
        lrank=sorted((i for i in range(n) if lex[i]>0),key=lambda i:(-lex[i],i))
        drank=[];dscores={}
        if method in ("dense","hybrid") and self.dense is not None:
            q=np.asarray(self.embedder.encode([question]),dtype=np.float32)
            scores,ids=self.dense.search(np.ascontiguousarray(q),n)
            drank=[int(i) for i in ids[0] if 0<=i<n]
            dscores={int(i):float(s) for i,s in zip(ids[0],scores[0]) if 0<=i<n}
        if method=="dense":
            if self.dense is None:raise ValueError("Dense backend unavailable")
            ranked=drank
        elif method=="lexical" or self.dense is None:ranked=lrank
        elif method=="hybrid":
            # Reciprocal rank fusion. Lexical evidence is independently required below.
            scores=Counter()
            for ranking in (lrank,drank):
                for r,i in enumerate(ranking,1):scores[i]+=1/(60+r)
            ranked=sorted(scores,key=lambda i:(-scores[i],i))
        else:raise ValueError("Unknown retrieval mode")
        return [{"page":self.chunks[i].page,"chunk_id":i,"text":self.chunks[i].text,
                 "lexical_score":float(lex[i]),"dense_score":dscores.get(i)} for i in ranked[:k]]

def answer_from_evidence_initial(question,results):
    """Return an exact source sentence, never a generated claim.
    Anchor overlap is a heuristic, not entailment; ambiguous queries can still fail.
    """
    q=set(terms(question))
    if len(q)<2:
        return {"status":"abstained","answer":"Not enough specific evidence in this document.","sources":[]}
    candidates=[]
    for r,source in enumerate(results):
        for sentence in re.split(r"(?<=[.!?])\s+",source["text"]):
            s=sentence.strip()
            candidates.append((len(q & set(terms(s)))/len(q),len(q & set(terms(s))),-r,s,source))
    if not candidates:
        return {"status":"abstained","answer":"No supporting passage found in this document.","sources":[]}
    confidence,matched,_,sentence,source=max(candidates,key=lambda c:(c[0],c[1],c[2],-len(c[3])))
    if confidence<.67 or matched<2:
        return {"status":"abstained","answer":"No sufficiently matching passage found. Try a more specific question.","sources":[]}
    return {"status":"evidence","answer":sentence,"sources":[{"page":source["page"],"chunk_id":source["chunk_id"],"text":source["text"],"quote":sentence}],
            "anchor_coverage":confidence}


def answer_from_evidence(question,results):
    """Select literal evidence with rare-anchor screening and weighted overlap.

    Stems align ordinary inflections, but semantic paraphrase, numerical reasoning,
    negation and ambiguous evidence are not guaranteed. A matching quote is not proof.
    """
    from nltk.stem.snowball import EnglishStemmer
    stemmer=EnglishStemmer()
    def stem_terms(text):
        return {stemmer.stem(w) for w in tokens(text)}
    q=stem_terms(question)
    if len(q)<2 or not results:
        return {"status":"abstained","answer":"No sufficiently specific supporting passage found.","sources":[]}
    df=Counter(w for r in results for w in stem_terms(r["text"]))
    n=len(results)
    weights={w:1+math.log((n+1)/(df[w]+1)) for w in q}
    total=sum(weights.values())
    # Rare anchors are more discriminating than repeated entity names. When the
    # rarest anchor is entirely absent, avoid answering only on the subject name.
    rarest=min(df[w] for w in q)
    rare={w for w in q if df[w]==rarest}
    candidates=[]
    for r,source in enumerate(results):
        for sentence in re.split(r"(?<=[.!?])\s+",source["text"]):
            sentence=sentence.strip()
            matched=q & stem_terms(sentence)
            coverage=sum(weights[w] for w in matched)/total
            if coverage>=.67 and len(matched)>=2 and matched & rare:
                candidates.append((coverage,len(matched),-r,-len(sentence),sentence,source))
    if not candidates:
        return {"status":"abstained","answer":"No sufficiently matching passage found. Try a more specific question.","sources":[]}
    coverage,_,_,_,sentence,source=max(candidates,key=lambda c:c[:4])
    return {"status":"evidence","answer":sentence,
            "sources":[{"page":source["page"],"chunk_id":source["chunk_id"],"text":source["text"],"quote":sentence}],
            "anchor_coverage":coverage}
