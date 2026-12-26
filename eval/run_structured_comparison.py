"""Compare frozen baseline and candidate QA policies; raw public PDF text is not saved."""
import argparse,hashlib,json,statistics,time
from pathlib import Path
from BACKEND.retrieval import DocumentIndex,DenseEmbedder,extract_pdf,chunk_pages,answer_from_evidence
from BACKEND.span_qa import SpanReader,contextual_span,MODEL,REVISION
from BACKEND.structured import extract_structured_pdf,structured_chunks,StemmedIndex,structured_answer
from eval.run_evaluation import normalize,make_pdf,package_versions
def load_cases(path,root):
    data=json.loads(path.read_text())
    if "source" in data:
        doc={"id":"nasa","source":data["source"],"sha256":data["sha256"],"cases":data["cases"]}
        return [(doc,(root/"nasa.pdf").read_bytes())]
    if data["documents"] and "pages" in data["documents"][0]:
        docs=[]
        for d in data["documents"]:
            cases=[{"id":c["id"],"question":c["question"],"pages":[c["page"]] if c["page"] is not None else [],"answers":[c["answer"]] if c["page"] is not None else []} for c in data["cases"] if c["doc"]==d["id"]]
            pdf=make_pdf(d["pages"])
            docs.append(({"id":d["id"],"sha256":hashlib.sha256(pdf).hexdigest(),"cases":cases},pdf))
        return docs
    return [(d,(root/(d["id"]+".pdf")).read_bytes()) for d in data["documents"]]

def assess(c,res,ans,elapsed,doc):
    ranked=[r["page"] for r in res]
    rank=next((i+1 for i,p in enumerate(ranked) if p in c["pages"]),None)
    page=ans["sources"][0]["page"] if ans["sources"] else None
    answerable=bool(c["pages"]);returned=ans["status"]=="evidence"
    correct=not returned if not answerable else returned and page in c["pages"] and any(normalize(a) in normalize(ans["answer"]) for a in c["answers"])
    return {"doc":doc,"id":c["id"],"answerable":answerable,"rank":rank,"retrieved_pages":ranked,"status":ans["status"],"cited_page":page,"correct":bool(correct),"literal":not returned or ans["answer"] in ans["sources"][0]["text"],"latency_ms":round(elapsed,3)}

def summary(rows,k=5):
    pos=[r for r in rows if r["answerable"]];neg=[r for r in rows if not r["answerable"]];ret=[r for r in rows if r["status"]=="evidence"]
    return {"answerable":len(pos),"correct":sum(r["correct"] for r in pos),
            "unsupported":len(neg),"unsupported_abstained":sum(r["correct"] for r in neg),
            "returned":len(ret),"returned_correct":sum(r["correct"] for r in ret),
            "page_recall_at_3":sum(r["rank"] is not None and r["rank"]<=3 for r in pos)/len(pos) if pos else None,
            "page_recall_at_5":sum(r["rank"] is not None and r["rank"]<=5 for r in pos)/len(pos) if pos and k>=5 else None,
            "literal_returns":sum(r["literal"] for r in ret),
            "median_ms":round(statistics.median(r["latency_ms"] for r in rows),3)}
def run(path,root,thresholds,debug=False):
    import torch;torch.set_num_threads(2)
    model=DenseEmbedder();qa=SpanReader();results={};manifest=[]
    for doc,pdf in load_cases(path,root):
        if hashlib.sha256(pdf).hexdigest()!=doc["sha256"]:raise ValueError("Bad file digest")
        t=time.perf_counter();pages=extract_pdf(pdf);idx=DocumentIndex(chunk_pages(pages),model);build=(time.perf_counter()-t)*1000
        st=StemmedIndex(structured_chunks(extract_structured_pdf(pdf)),model)
        manifest.append({"id":doc["id"],"source":doc.get("source"),"sha256":doc["sha256"],"pages":len(pages),"chunks":len(idx.chunks),"structured_chunks":len(st.chunks),"build_ms":round(build,3)})
        # Warm reader separately from query measurements.
        qa.candidates("What is the document about?",st.rank("What is the document about?",5))
        for case in doc["cases"]:
            q=case["question"]
            t=time.perf_counter();res=idx.rank(q,3,"hybrid");old=answer_from_evidence(q,res);ms=(time.perf_counter()-t)*1000
            results.setdefault("baseline_hybrid3",[]).append(assess(case,res,old,ms,doc["id"]))
            t=time.perf_counter();res=st.rank(q,5,"hybrid");structured=structured_answer(q,res);struct_ms=(time.perf_counter()-t)*1000
            results.setdefault("structured_hybrid5",[]).append(assess(case,res,structured,struct_ms,doc["id"]))
            t=time.perf_counter();candidates=qa.candidates(q,res);qa_ms=struct_ms+(time.perf_counter()-t)*1000
            for threshold in thresholds:
                start=time.perf_counter();ans=contextual_span(q,candidates,threshold);ms=qa_ms+(time.perf_counter()-start)*1000
                row=assess(case,res,ans,ms,doc["id"]);results.setdefault(f"contextual_margin_{threshold:g}",[]).append(row)
                fallback=structured if structured["status"]=="evidence" else ans
                results.setdefault(f"structured_fallback_{threshold:g}",[]).append(assess(case,res,fallback,struct_ms if structured["status"]=="evidence" else ms,doc["id"]))
                if debug:print(case["id"],threshold,ans.get("span_margin"),row["correct"],ans["answer"][:150],flush=True)
    return {"cases_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"model":MODEL,"revision":REVISION,"packages":package_versions(),"documents":manifest,"methods":{k:{"overall":summary(v,3 if k=="baseline_hybrid3" else 5),"per_document":{d["id"]:summary([r for r in v if r["doc"]==d["id"]],3 if k=="baseline_hybrid3" else 5) for d in manifest},"rows":v} for k,v in results.items()}}
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--cases",type=Path,required=True);p.add_argument("--pdf-root",type=Path,required=True);p.add_argument("--threshold",nargs="+",type=float,required=True);p.add_argument("--output",type=Path,required=True);p.add_argument("--debug",action="store_true");a=p.parse_args()
    report=run(a.cases,a.pdf_root,a.threshold,a.debug);a.output.write_text(json.dumps(report,indent=2)+"\n");print({k:v["overall"] for k,v in report["methods"].items()})
