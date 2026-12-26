"""Optional local SQuAD2 reader: compare extractive span logits to an explicit null.
No generation, no external API. Scores are margins, not calibrated probabilities.
"""
from __future__ import annotations
from dataclasses import dataclass
import re
from .retrieval import tokens

MODEL = "deepset/minilm-uncased-squad2"
REVISION = "934656cdda79824eabf503ed56e15c01ddbdbe3f"
MAX_LENGTH = 384
MAX_ANSWER_TOKENS = 40

@dataclass(frozen=True)
class Span:
    start: int
    end: int
    margin: float

def best_span(start_logits, end_logits, offsets, sequence_ids, null_index=0, max_answer_tokens=MAX_ANSWER_TOKENS):
    """Find best valid contiguous context-only span. End offset is exclusive."""
    if len(start_logits)!=len(end_logits) or len(offsets)!=len(sequence_ids) or len(offsets)!=len(start_logits):
        raise ValueError("Mismatched token arrays")
    null=float(start_logits[null_index])+float(end_logits[null_index])
    best=None
    for i,(lo,hi) in enumerate(offsets):
        if sequence_ids[i]!=1 or hi<=lo:
            continue
        for j in range(i,min(i+max_answer_tokens,len(offsets))):
            left,right=offsets[j]
            if sequence_ids[j]!=1 or right<=left:break
            m=float(start_logits[i])+float(end_logits[j])-null
            if best is None or m>best.margin:
                best=Span(lo,right,m)
    return best

class SpanReader:
    def __init__(self):
        from transformers import AutoTokenizer, AutoModelForQuestionAnswering
        self.tokenizer=AutoTokenizer.from_pretrained(MODEL,revision=REVISION,use_fast=True,trust_remote_code=False)
        self.model=AutoModelForQuestionAnswering.from_pretrained(MODEL,revision=REVISION,trust_remote_code=False,use_safetensors=True).eval()
    def candidates(self,question,results):
        import torch
        if not results:return []
        # Preserve offsets into original normalized chunk text, including overlap
        # windows if a question/context exceeds the model input length.
        enc=self.tokenizer([question]*len(results),[r["text"] for r in results],
                           truncation="only_second",max_length=MAX_LENGTH,stride=80,
                           padding=True,return_overflowing_tokens=True,
                           return_offsets_mapping=True,return_tensors="pt")
        offsets=enc.pop("offset_mapping").tolist()
        mapping=enc.pop("overflow_to_sample_mapping").tolist()
        sequence_ids=[enc.sequence_ids(i) for i in range(len(mapping))]
        with torch.inference_mode():out=self.model(**enc)
        found=[]
        for i,k in enumerate(mapping):
            span=best_span(out.start_logits[i].tolist(),out.end_logits[i].tolist(),offsets[i],sequence_ids[i])
            if span is not None:
                source=results[k];answer=source["text"][span.start:span.end]
                found.append((span.margin,k,answer,source,span.start,span.end))
        return sorted(found,key=lambda x:(-x[0],x[1],x[4]))

def select_span(question, candidates, margin_threshold=1.0):
    """Choose the highest scoring literal span above null and anchor checks."""
    from nltk.stem.snowball import EnglishStemmer
    stem=EnglishStemmer()
    q={stem.stem(w) for w in tokens(question)}
    if len(q)<2:candidates=[]
    for margin,rank,answer,source,start,end in candidates:
        if margin<margin_threshold:break
        # Require topical overlap in the context rather than accepting an
        # arbitrary high-scoring span. This is still not semantic entailment.
        s={stem.stem(w) for w in tokens(source["text"])}
        if len(q&s)<2 or len(q&s)/len(q)<.4:continue
        if not answer.strip() or source["text"][start:end]!=answer:continue
        # Avoid returning a token consisting only of punctuation.
        if not re.search(r"\w",answer):continue
        return {"status":"evidence","answer":answer,"sources":[{"page":source["page"],"chunk_id":source["chunk_id"],"text":source["text"],"quote":answer}],
                "span_margin":round(margin,4),"answer_mode":"span_qa"}
    return {"status":"abstained","answer":"No sufficiently matching answer span found.","sources":[],"answer_mode":"span_qa"}

def contextual_span(question,candidates,margin_threshold=5.0):
    from .structured import sentence_ranges,stem_terms
    q=stem_terms(question)
    if len(q)<2:candidates=[]
    for margin,rank,answer,source,start,end in candidates:
        if margin<margin_threshold:break
        if not answer.strip() or source["text"][start:end]!=answer:continue
        for lo,hi in sentence_ranges(source["text"]):
            if lo<=start<end<=hi:
                quote=source["text"][lo:hi]
                # Reject unrelated same-page spans, not just unrelated chunks.
                covered=len(q&stem_terms(quote))
                if covered<2 or covered/len(q)<.45:break
                return {"status":"evidence","answer":quote,"answer_span":answer,"sources":[{"page":source["page"],"chunk_id":source["chunk_id"],"text":source["text"],"quote":quote}],"span_margin":round(margin,4),"answer_mode":"contextual_span"}
    return {"status":"abstained","answer":"No sufficiently matching answer span found.","sources":[],"answer_mode":"contextual_span"}
