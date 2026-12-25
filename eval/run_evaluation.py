"""Reproduce exact synthetic PDFs, evaluate page retrieval and answer outcomes."""
import argparse,json,time,statistics,re,hashlib,platform
from importlib.metadata import version,PackageNotFoundError
from pathlib import Path
from io import BytesIO
from reportlab.pdfgen import canvas
from reportlab.lib.utils import simpleSplit
from BACKEND.retrieval import extract_pdf,chunk_pages,DocumentIndex,DenseEmbedder,answer_from_evidence,answer_from_evidence_initial

def make_pdf(pages):
    b=BytesIO();c=canvas.Canvas(b,invariant=True)
    for page in pages:
        t=c.beginText(40,780)
        for line in simpleSplit(page,"Helvetica",12,500):t.textLine(line)
        c.drawText(t);c.showPage()
    c.save();return b.getvalue()

def package_versions():
    out={}
    for name in ("numpy","pypdf","reportlab","nltk","torch","sentence-transformers","faiss-cpu","transformers"):
        try:out[name]=version(name)
        except PackageNotFoundError:pass
    return out

def normalize(s):return " ".join(re.findall(r"[a-z0-9]+",s.lower()))

def median(v):return round(statistics.median(v),3) if v else None

def run(path,methods,flan_model=None,policy="revised"):
    answer_fn=answer_from_evidence if policy=="revised" else answer_from_evidence_initial
    raw=path.read_bytes();data=json.loads(raw);cases=data["cases"]
    use_dense=any(m!="lexical" for m in methods)
    if use_dense:
        import torch;torch.set_num_threads(2)
        embedder=DenseEmbedder()
    else:embedder=None
    gen=None
    if flan_model:
        from transformers import pipeline
        gen=pipeline("text2text-generation",model=flan_model,revision="7bcac572ce56db69c1ea7c8af255c5d7c9672fc2" if flan_model=="google/flan-t5-base" else None,device=-1,max_new_tokens=64)
    indices={};manifest={};build={}
    for doc in data["documents"]:
        pdf=make_pdf(doc["pages"]);manifest[doc["id"]]=hashlib.sha256(pdf).hexdigest()
        t=time.perf_counter();indices[doc["id"]]=DocumentIndex(chunk_pages(extract_pdf(pdf)),embedder);build[doc["id"]]=round((time.perf_counter()-t)*1000,3)
    out={}
    for method in methods:
        # One discarded warm-up to avoid charging import/model startup to query latency.
        warm=next(iter(indices.values()));answer_fn("document evidence",warm.rank("document evidence",3,method))
        rows=[]
        for case in cases:
            idx=indices[case["doc"]];q=case["question"]
            t=time.perf_counter();results=idx.rank(q,3,method);re_ms=(time.perf_counter()-t)*1000
            t=time.perf_counter();ans=answer_fn(q,results);answer_ms=(time.perf_counter()-t)*1000
            pages=[r["page"] for r in results];expected=case["page"]
            rank=pages.index(expected)+1 if expected in pages else None
            correct=ans["status"]=="abstained" if expected is None else (ans["status"]=="evidence" and normalize(case["answer"]) in normalize(ans["answer"]) and ans["sources"][0]["page"]==expected)
            rows.append({"id":case["id"],"expected_page":expected,"expected_answer":case["answer"],"retrieved_pages":pages,"rank":rank,"status":ans["status"],"answer":ans["answer"],"cited_page":ans["sources"][0]["page"] if ans["sources"] else None,"correct":correct,"retrieval_ms":round(re_ms,3),"answer_ms":round(answer_ms,3),"literal_quote":ans["status"]=="abstained" or ans["answer"] in ans["sources"][0]["text"]})
        out[method]=report(rows)
    if gen:
        rows=[]
        for case in cases:
            q=case["question"];idx=indices[case["doc"]];t=time.perf_counter();results=idx.rank(q,3,"dense");re_ms=(time.perf_counter()-t)*1000
            prompt="Answer the question using only the context below.\n\nContext:\n"+"\n".join(r["text"] for r in results)+"\n\nQuestion:\n"+q+"\n\nAnswer:"
            t=time.perf_counter();answer=gen(prompt,truncation=True,do_sample=False)[0]["generated_text"];answer_ms=(time.perf_counter()-t)*1000
            pages=[r["page"] for r in results];expected=case["page"]
            rank=pages.index(expected)+1 if expected in pages else None
            abstain=normalize(answer) in {"unknown","not enough information","cannot answer","not mentioned","unanswerable","not provided","no information"}
            correct=abstain if expected is None else normalize(case["answer"]) in normalize(answer)
            rows.append({"id":case["id"],"expected_page":expected,"expected_answer":case["answer"],"retrieved_pages":pages,"rank":rank,"status":"abstained" if abstain else "generated","answer":answer,"cited_page":None,"correct":correct,"retrieval_ms":round(re_ms,3),"answer_ms":round(answer_ms,3),"literal_quote":any(normalize(answer) in normalize(r["text"]) for r in results) if answer else False})
        out["dense_flan_baseline"]=report(rows)
    return {"source_kind":"fictional_hand_labelled_cases","evidence_policy":policy,"dataset_sha256":hashlib.sha256(raw).hexdigest(),"pdf_sha256":manifest,"python":platform.python_version(),"cpu":platform.machine(),"packages":package_versions(), "dense_revision":"1110a243fdf4706b3f48f1d95db1a4f5529b4d41" if use_dense else None, "generator_revision":"7bcac572ce56db69c1ea7c8af255c5d7c9672fc2" if flan_model=="google/flan-t5-base" else None,"dense_model":"sentence-transformers/all-MiniLM-L6-v2" if use_dense else None,"generator":flan_model,"index_build_ms":build,"methods":out}

def report(rows):
    pos=[r for r in rows if r["expected_page"] is not None];neg=[r for r in rows if r["expected_page"] is None]
    returned=[r for r in rows if r["status"]!="abstained"]
    return {"cases":len(rows),"answerable":len(pos),"unanswerable":len(neg),"recall_at_1":sum(r["rank"]==1 for r in pos)/len(pos),"recall_at_3":sum(r["rank"] is not None for r in pos)/len(pos),"mrr_at_3":sum(1/r["rank"] for r in pos if r["rank"])/len(pos),"answerable_correct":sum(r["correct"] for r in pos),"unanswerable_abstained":sum(r["correct"] for r in neg),"unanswerable_false_answer":sum(not r["correct"] for r in neg),"returned_answers":len(returned),"returned_correct":sum(r["correct"] for r in returned),"literal_evidence_returns":sum(r["literal_quote"] for r in returned),"median_retrieval_ms":median([r["retrieval_ms"] for r in rows]),"median_answer_ms":median([r["answer_ms"] for r in rows]),"median_total_ms":median([r["retrieval_ms"]+r["answer_ms"] for r in rows]),"rows":rows}
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--cases",type=Path,default=Path("eval/cases.json"));p.add_argument("--methods",nargs="+",default=["lexical","dense","hybrid"]);p.add_argument("--flan-model");p.add_argument("--policy",choices=["initial","revised"],default="revised");p.add_argument("--output",type=Path,default=Path("eval/results.json"));args=p.parse_args()
    result=run(args.cases,args.methods,args.flan_model,args.policy);args.output.write_text(json.dumps(result,indent=2)+"\n")
    for method,report in result["methods"].items():print(method,{k:v for k,v in report.items() if k!="rows"})
