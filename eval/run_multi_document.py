"""Exercise actual FastAPI upload, multi-ask, citations, and comparison flags."""
import argparse,hashlib,json,os,statistics
from io import BytesIO
from pathlib import Path
from fastapi.testclient import TestClient
from reportlab.pdfgen import canvas
from BACKEND import app as api

def pdf(pages):
    b=BytesIO();c=canvas.Canvas(b)
    for text in pages:
        for i,s in enumerate(text.split('. ')):
            c.drawString(36,790-i*20,s if s.endswith('.') else s+'.')
        c.showPage()
    c.save();return b.getvalue()

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--mode',choices=['structured','span_fallback'],required=True);p.add_argument('--retrieval',choices=['lexical','hybrid'],required=True);a=p.parse_args()
    path=Path('eval/multi_document_cases.json');raw=path.read_bytes();suite=json.loads(raw)
    os.environ['DOCCHAT_RETRIEVAL']=a.retrieval;os.environ['DOCCHAT_ANSWER_MODE']=a.mode;api.store.clear();client=TestClient(api.app)
    ids={}
    for key,doc in suite['documents'].items():
        r=client.post('/index_pdf',files={'file':(doc['filename'],pdf(doc['pages']),'application/pdf')});r.raise_for_status();ids[key]=r.json()['document_id']
    # One warm-up, separate from labelled queries; model load might occur later if no fallback is needed here.
    warm=client.post('/ask_many',json={'document_ids':[ids['current']], 'question':'Who funded the Orion workshop?'});warm.raise_for_status()
    rows=[]
    for case in suite['cases']:
        chosen=case['selection'];r=client.post('/ask_many',json={'document_ids':[ids[k] for k in chosen],'question':case['question']});r.raise_for_status();data=r.json()
        assert [g['document_id'] for g in data['documents']]==[ids[k] for k in chosen]
        outcomes=[]
        for key,group in zip(chosen,data['documents']):
            expected=case['answers'][key];sources=group['sources'];assert all(s['document_id']==ids[key] and s['filename']==suite['documents'][key]['filename'] and s['quote'] in s['text'] for s in sources)
            correct=(group['status']=='abstained' and not sources) if expected is None else any(s['page']==expected[0] and expected[1].casefold() in s['quote'].casefold() for s in sources)
            outcomes.append({'document':key,'expected':expected,'status':group['status'],'correct':correct,'page':sources[0]['page'] if sources else None,'quote':sources[0]['quote'] if sources else None})
        flag=bool(data['comparison_flags']);rows.append({'id':case['id'],'outcomes':outcomes,'flag_expected':case['flag'],'flag_detected':flag,'latency_ms':data['latency_ms']})
        print(case['id'],sum(x['correct'] for x in outcomes),'/',len(outcomes),'flag',flag,flush=True)
    all_outcomes=[x for row in rows for x in row['outcomes']];answerable=[x for x in all_outcomes if x['expected'] is not None];absent=[x for x in all_outcomes if x['expected'] is None]
    out={'suite_sha256':hashlib.sha256(raw).hexdigest(),'mode':a.mode,'retrieval':a.retrieval,'queries':len(rows),'answerable_correct':sum(x['correct'] for x in answerable),'answerable_total':len(answerable),'unsupported_refused':sum(x['correct'] for x in absent),'unsupported_total':len(absent),'flags_correct':sum(r['flag_expected']==r['flag_detected'] for r in rows),'flags_total':len(rows),'median_api_ms':round(statistics.median(r['latency_ms'] for r in rows),3),'rows':rows}
    a.output.write_text(json.dumps(out,indent=2)+'\n');print({k:v for k,v in out.items() if k!='rows'})
if __name__=='__main__':main()
