"""Streamlit AppTest with synthetic uploads and actual FastAPI requests in-process.
Streamlit 1.47 file uploader isn't supported by AppTest, so inject uploaded files only.
"""
from pathlib import Path
from unittest.mock import patch
import os,json
from types import SimpleNamespace
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest
import streamlit as st
from BACKEND import app as api
from eval.run_multi_document import pdf

def main():
    os.environ.update(DOCCHAT_RETRIEVAL='lexical',DOCCHAT_ANSWER_MODE='structured')
    api.store.clear();client=TestClient(api.app)
    payloads=[pdf(['The ferry fee is 24 rupees.']),pdf(['The ferry fee is 63 rupees.'])]
    files=[SimpleNamespace(name='report.pdf',getvalue=lambda payload=payload:payload) for payload in payloads]
    calls=[]
    def post(url,**kw):
        calls.append(url.rsplit('/',1)[-1]);kw.pop('timeout',None);return client.post('/'+url.rsplit('/',1)[-1],**kw)
    def delete(url,**kw):
        calls.append('delete');return client.delete('/documents/'+url.rsplit('/',1)[-1])
    with patch.object(st.sidebar,'file_uploader',side_effect=lambda *args,**kwargs:list(files)),patch('requests.post',side_effect=post),patch('requests.delete',side_effect=delete):
        at=AppTest.from_file('FRONTEND/app.py',default_timeout=20).run()
        assert not at.exception,at.exception
        assert len(at.checkbox)==2 and len(api.store)==2
        at.text_input[0].set_value('What is the ferry fee?');at.button[0].click().run()
        assert not at.exception,at.exception
        assert any('2 of 2' in e.value for e in at.subheader)
        assert any('different numbers' in e.value for e in at.warning)
        assert any('24 rupees' in e.value for e in at.markdown) and any('63 rupees' in e.value for e in at.markdown)
        assert calls.count('index_pdf')==2
        at.checkbox[1].uncheck();at.button[0].click().run()
        assert any('1 of 1' in e.value for e in at.subheader)
        assert not at.warning
        assert any('24 rupees' in e.value for e in at.markdown) and not any('63 rupees' in e.value for e in at.markdown)
        files.pop(1);at.run();assert len(api.store)==1 and calls.count('delete')==1
        at.button[0].click().run();assert not at.exception and any('1 of 1' in e.value for e in at.subheader)
        assert calls.count('index_pdf')==2
    print('PASS: two uploads, same filename, both citations, discrepancy warning, deselection, removal, no redundant indexing.')
if __name__=='__main__':main()
