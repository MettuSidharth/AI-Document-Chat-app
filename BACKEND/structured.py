"""Structure-aware passage indexing and extractive answer candidates.
Keeps page boundaries and explicit bullet/list rows. PDF extraction order remains
a limitation; this is not OCR or a general table parser.
"""
from __future__ import annotations
from io import BytesIO
import math,re
from collections import Counter
from pypdf import PdfReader
from .retrieval import Chunk,InvalidPDF,MAX_BYTES,MAX_PAGES,MAX_CHUNKS,tokens,DocumentIndex
from nltk.stem.snowball import EnglishStemmer
STEM=EnglishStemmer()
def stem_terms(text):
    return {STEM.stem(w) for w in tokens(text)}
# Keep common abbreviations from being treated as sentence terminators.
ABBREVIATIONS=re.compile(r"\b(?:[A-Za-z]\.){2,}|\b(?:Mr|Mrs|Dr|Prof|Fig|No|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\.",re.I)
def sentence_ranges(text):
    protected=set()
    for match in ABBREVIATIONS.finditer(text):
        protected.update(i for i in range(match.start(),match.end()) if text[i]==".")
    start=0
    for m in re.finditer(r"(?<=[.!?])\s+|\n+",text):
        if "\n" not in m.group() and m.start()-1 in protected:continue
        lo=start;hi=m.start()
        while lo<hi and text[lo].isspace():lo+=1
        while hi>lo and text[hi-1].isspace():hi-=1
        if hi>lo:yield lo,hi
        start=m.end()
    lo=start;hi=len(text)
    while lo<hi and text[lo].isspace():lo+=1
    while hi>lo and text[hi-1].isspace():hi-=1
    if hi>lo:yield lo,hi

def normalize_layout(raw):
    # PDF extraction has soft wraps, line hyphenation and explicit bullet markers.
    # Keep list rows or key-value records, join ordinary wrapped prose.
    raw=re.sub(r"(?<=[A-Za-z])[-\u00ad]\s*\n\s*(?=[a-z])","",raw)
    lines=[re.sub(r"[\t \r]+"," ",s).strip() for s in raw.splitlines()]
    out=[]
    row=re.compile(r"^(?:[•●▪◦\x17]|zz\s+|\d+[.)]\s+|[A-Z][^:]{1,55}:)")
    for line in lines:
        if not line:continue
        if re.fullmatch(r"\d+",line):continue
        if not out or row.match(line) or re.search(r"[.!?]$",out[-1]) or (len(out[-1].split())<6 and not out[-1][-1:].islower()):
            out.append(line)
        else:out[-1]+=" "+line
    return "\n".join(out)
def extract_structured_pdf(data):
    if not data or len(data)>MAX_BYTES or not data.startswith(b"%PDF-"):raise InvalidPDF("Expected a PDF up to 15 MiB.")
    try:
        reader=PdfReader(BytesIO(data))
        if reader.is_encrypted:raise InvalidPDF("Password-protected PDF is unsupported.")
        if len(reader.pages)>MAX_PAGES:raise InvalidPDF("PDF exceeds the 250-page limit.")
        pages=[(i+1,normalize_layout(p.extract_text() or "")) for i,p in enumerate(reader.pages)]
    except InvalidPDF:raise
    except Exception as exc:raise InvalidPDF("PDF could not be parsed.") from exc
    if not any(t for _,t in pages):raise InvalidPDF("No extractable text. OCR/scanned PDFs are not supported.")
    return pages
def structured_chunks(pages,max_words=155,overlap_units=2):
    if max_words<1 or overlap_units<0:raise ValueError("Invalid chunk parameters")
    chunks=[]
    for page,text in pages:
        units=[]
        for a,b in sentence_ranges(text):
            phrase=text[a:b];words=phrase.split()
            # Bound long run-on lines without dropping words.
            units.extend([" ".join(words[i:i+max_words]) for i in range(0,len(words),max_words)])
        i=0
        while i<len(units):
            j=i;size=0
            while j<len(units) and size+len(units[j].split())<=max_words:
                size+=len(units[j].split());j+=1
            chunks.append(Chunk(page,len(chunks),"\n".join(units[i:j])))
            if len(chunks)>MAX_CHUNKS:raise InvalidPDF("Document exceeds the chunk limit.")
            if j==len(units):break
            i=max(i+1,j-overlap_units)
    return chunks

class StemmedIndex(DocumentIndex):
    """BM25 stemmed terms plus unchanged MiniLM embeddings and RRF."""
    def __init__(self,chunks,embedder=None):
        super().__init__(chunks,embedder)
        import numpy as np
        self.counts=[Counter(STEM.stem(t) for t in tokens(c.text)) for c in chunks]
        self.lengths=np.array([sum(x.values()) for x in self.counts],dtype=float)
        self.avg_length=max(float(self.lengths.mean()),1.)
        self.df=Counter(w for c in self.counts for w in c)
    def lexical_scores(self,question):
        import numpy as np
        out=np.zeros(len(self.chunks))
        n=len(self.chunks)
        for w in stem_terms(question):
            df=self.df[w]
            if not df:continue
            idf=math.log(1+(n-df+.5)/(df+.5))
            for i,counts in enumerate(self.counts):
                f=counts[w]
                if f:out[i]+=idf*f*2.2/(f+1.2*(.25+.75*self.lengths[i]/self.avg_length))
        return out

def structured_answer(question,results):
    q=stem_terms(question)
    if len(q)<2 or not results:return {"status":"abstained","answer":"No sufficiently specific supporting passage found.","sources":[]}
    # Preserve rare anchor refusal behavior, but don't fragment abbreviations.
    df=Counter(w for r in results for w in stem_terms(r["text"]))
    n=len(results);weights={w:1+math.log((n+1)/(df[w]+1)) for w in q};total=sum(weights.values())
    rare={w for w in q if df[w]==min(df[t] for t in q)}
    candidates=[]
    for r,source in enumerate(results):
        for lo,hi in sentence_ranges(source["text"]):
            sentence=source["text"][lo:hi];matched=q&stem_terms(sentence)
            coverage=sum(weights[w] for w in matched)/total
            if coverage>=.67 and len(matched)>=2 and matched&rare:
                candidates.append((coverage,len(matched),-r,-len(sentence),sentence,source))
    if not candidates:return {"status":"abstained","answer":"No sufficiently matching passage found.","sources":[]}
    coverage,_,_,_,sentence,source=max(candidates,key=lambda c:c[:4])
    return {"status":"evidence","answer":sentence,"sources":[{"page":source["page"],"chunk_id":source["chunk_id"],"text":source["text"],"quote":sentence}],"anchor_coverage":coverage}
