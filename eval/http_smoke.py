"""Launch the actual HTTP backend with fictional PDFs and test lifecycle."""
import argparse,json,os,subprocess,sys,time,socket,urllib.request
from pathlib import Path
import httpx
from eval.run_evaluation import make_pdf

def port():
    with socket.socket() as s:s.bind(("127.0.0.1",0));return s.getsockname()[1]
def smoke(mode):
    p=port();url=f"http://127.0.0.1:{p}"
    env=os.environ.copy();env["DOCCHAT_RETRIEVAL"]=mode
    proc=subprocess.Popen([sys.executable,"-m","uvicorn","BACKEND.app:app","--host","127.0.0.1","--port",str(p)],env=env,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    try:
        for _ in range(90):
            try:
                if urllib.request.urlopen(url,timeout=1).status==200:break
            except Exception:time.sleep(1)
        else:raise RuntimeError("HTTP server did not start")
        with httpx.Client(base_url=url,timeout=180,trust_env=False) as client:
            result={"mode":mode,"home":client.get("/").status_code}
            def upload(pages):
                t=time.perf_counter();r=client.post("/index_pdf",files={"file":("same.pdf",make_pdf(pages),"application/pdf")});r.raise_for_status()
                return r.json()["document_id"],round((time.perf_counter()-t)*1000,3)
            a,cold=upload(["The archive fee is 41 rupees.","The workshop starts on 7 June."])
            b,warm=upload(["The archive fee is 92 rupees."])
            a1=client.post("/ask",json={"document_id":a,"question":"What is the archive fee?"})
            b1=client.post("/ask",json={"document_id":b,"question":"What is the archive fee?"})
            no=client.post("/ask",json={"document_id":a,"question":"What is the stadium phone number?"})
            cite=client.post("/ask",json={"document_id":a,"question":"When does the workshop start?"})
            assert a!=b and all(r.status_code==200 for r in (a1,b1,no,cite))
            assert "41" in a1.json()["answer"] and "92" in b1.json()["answer"]
            assert no.json()["status"]=="abstained" and cite.json()["sources"][0]["page"]==2
            assert client.delete("/documents/"+a).status_code==200
            gone=client.post("/ask",json={"document_id":a,"question":"archive fee"}).status_code
            assert gone==404
            return {**result,"upload_1_ms_including_model_start":cold,"upload_2_ms_warm":warm,"same_filename_isolated":True,"citation_page":2,"unanswerable_abstained":True,"deleted_document_404":True,"answer_backend_latency_ms":[a1.json()["latency_ms"],b1.json()["latency_ms"]]}
    finally:
        proc.terminate()
        try:proc.wait(timeout=5)
        except subprocess.TimeoutExpired:proc.kill()
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--mode",choices=["lexical","hybrid"],default="hybrid");p.add_argument("--output",type=Path,default=Path("eval/http_smoke_results.json"));a=p.parse_args()
    r=smoke(a.mode);a.output.write_text(json.dumps(r,indent=2)+"\n");print(r)
