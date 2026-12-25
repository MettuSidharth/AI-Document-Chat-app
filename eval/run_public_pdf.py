"""Run a fixed real public PDF test; do not include source quotes in output."""
import argparse,json,hashlib,time,statistics,platform
from pathlib import Path
from BACKEND.retrieval import extract_pdf,chunk_pages,DocumentIndex,DenseEmbedder,answer_from_evidence
from eval.run_evaluation import normalize,package_versions
def run(pdf_path,cases_path):
    data=json.loads(cases_path.read_text());pdf=pdf_path.read_bytes()
    if hashlib.sha256(pdf).hexdigest()!=data["sha256"]:raise ValueError("Source PDF SHA-256 differs")
    import torch;torch.set_num_threads(2)
    model=DenseEmbedder();start=time.perf_counter()
    pages=extract_pdf(pdf);chunks=chunk_pages(pages);idx=DocumentIndex(chunks,model)
    build_ms=(time.perf_counter()-start)*1000
    reports={}
    for method in ("lexical","dense","hybrid"):
        # Warm once before measuring.
        answer_from_evidence("Mars mission timeline",idx.rank("Mars mission timeline",3,method))
        rows=[]
        for c in data["cases"]:
            t=time.perf_counter();results=idx.rank(c["question"],3,method)
            ans=answer_from_evidence(c["question"],results);ms=(time.perf_counter()-t)*1000
            ranked=[r["page"] for r in results];rank=next((i+1 for i,p in enumerate(ranked) if p in c["pages"]),None)
            page=ans["sources"][0]["page"] if ans["sources"] else None
            correct=(ans["status"]=="abstained") if not c["pages"] else (ans["status"]=="evidence" and page in c["pages"] and any(normalize(a) in normalize(ans["answer"]) for a in c["answers"]))
            rows.append({"case":c["id"],"answerable":bool(c["pages"]),"rank":rank,"retrieved_pages":ranked,"status":ans["status"],"cited_page":page,"correct":correct,"literal_quote":ans["status"]=="abstained" or ans["answer"] in ans["sources"][0]["text"],"latency_ms":round(ms,3)})
        pos=[r for r in rows if r["answerable"]];neg=[r for r in rows if not r["answerable"]];ret=[r for r in rows if r["status"]!="abstained"]
        reports[method]={"recall_at_1":sum(r["rank"]==1 for r in pos)/len(pos),"recall_at_3":sum(r["rank"] is not None for r in pos)/len(pos),"mrr_at_3":sum(1/r["rank"] for r in pos if r["rank"])/len(pos),"answerable_correct":sum(r["correct"] for r in pos),"answerable":len(pos),"unsupported_abstained":sum(r["correct"] for r in neg),"unsupported":len(neg),"returned_correct":sum(r["correct"] for r in ret),"returned_answers":len(ret),"median_query_ms":round(statistics.median(r["latency_ms"] for r in rows),3),"rows":rows}
    return {"source":data["source"],"sha256":data["sha256"],"cases_sha256":hashlib.sha256(cases_path.read_bytes()).hexdigest(),"source_kind":"real_public_pdf_hand_labelled","pages":len(pages),"chunks":len(chunks),"index_build_ms":round(build_ms,3),"model_revision":"1110a243fdf4706b3f48f1d95db1a4f5529b4d41","packages":package_versions(),"methods":reports}
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--pdf",type=Path,required=True);p.add_argument("--cases",type=Path,default=Path("eval/nasa_cases.json"));p.add_argument("--output",type=Path,default=Path("eval/nasa_results.json"));a=p.parse_args()
    r=run(a.pdf,a.cases);a.output.write_text(json.dumps(r,indent=2)+"\n")
    for method,report in r["methods"].items():print(method,{k:v for k,v in report.items() if k!="rows"})
