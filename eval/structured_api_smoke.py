"""Exercise the actual pinned reader through FastAPI's in-process HTTP interface."""
import argparse,hashlib,json,os
from pathlib import Path
from fastapi.testclient import TestClient
from BACKEND import app as api

def run(path):
    import torch
    torch.set_num_threads(2)
    os.environ["DOCCHAT_RETRIEVAL"]="hybrid"
    os.environ["DOCCHAT_ANSWER_MODE"]="span_fallback"
    api.store.clear()
    data=path.read_bytes()
    if hashlib.sha256(data).hexdigest()!="ebf82bfe195b328c01a173ac27ca2c0f8e1589ad0af534fc674be14dfd4e52e2":
        raise ValueError("Source PDF digest differs")
    client=TestClient(api.app)
    r=client.post("/index_pdf",files={"file":("sample.pdf",data,"application/pdf")})
    r.raise_for_status();d=r.json();assert d["answer_mode"]=="span_fallback"
    rows=[]
    for q,match,pages in [
        ("What time EDT was the Mars 2020 launch?","7:50 a.m. EDT",[14,16]),
        ("How many photos did Mariner 4 return?","21 photos",[69]),
        ("What is the Wi-Fi password for the Perseverance rover?",None,[]),
    ]:
        response=client.post("/ask",json={"document_id":d["document_id"],"question":q})
        response.raise_for_status();o=response.json()
        ok=(o["status"]=="abstained") if match is None else (
            o["status"]=="evidence" and match in o["answer"] and
            o["sources"][0]["page"] in pages and o["answer"] in o["sources"][0]["text"])
        assert ok,(q,o["status"])
        rows.append({"question":q,"status":o["status"],"page":o["sources"][0]["page"] if o["sources"] else None,"correct":ok,"latency_ms":o["latency_ms"]})
    assert client.delete("/documents/"+d["document_id"]).status_code==200
    assert client.post("/ask",json={"document_id":d["document_id"],"question":"Any question here?"}).status_code==404
    return {"entrypoint":"FastAPI TestClient with actual pinned local models and real NASA PDF; not HTTP network timing","mode":"span_fallback","pages":d["pages"],"chunks":d["total_chunks"],"rows":rows,"lookup_after_delete_404":True}
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--pdf",type=Path,required=True);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    result=run(a.pdf);a.output.write_text(json.dumps(result,indent=2)+"\n");print(result)
