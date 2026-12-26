import hashlib
import os
import requests
import streamlit as st

BACKEND_URL=os.getenv("DOCCHAT_BACKEND_URL","http://127.0.0.1:8000")
MAX_FILES=8
st.set_page_config(page_title="PDF Evidence Assistant",page_icon="📄",layout="wide")
st.sidebar.title("Document library")
uploads=st.sidebar.file_uploader("Upload up to 8 text PDFs (15 MiB each)",type=["pdf"],accept_multiple_files=True)
indexed=st.session_state.setdefault("indexed_documents",{})

# A filename alone is not an identity; distinguish same-name PDFs by content.
files={}
for uploaded in uploads:
    payload=uploaded.getvalue()
    fingerprint=hashlib.sha256(uploaded.name.encode("utf-8")+b"\0"+payload).hexdigest()
    files[fingerprint]=(uploaded.name,payload)

def forget_index(key):
    old=indexed.pop(key,None)
    if old is not None:
        try:requests.delete(f"{BACKEND_URL}/documents/{old['document_id']}",timeout=5)
        except requests.RequestException:pass  # expiry is still enforced by the backend

def rebuild_indexes():
    for key in list(indexed):forget_index(key)

# Remove stale UI capabilities and best-effort delete unreachable server indexes.
for key in list(indexed):
    if key not in files:forget_index(key)

selected=[]
labels={}
if len(files)>MAX_FILES:
    st.sidebar.error("Select at most eight distinct PDFs. No search is available until you reduce the upload list.")
else:
    for key,(name,payload) in files.items():
        if key not in indexed:
            try:
                with st.spinner(f"Indexing {name}…"):
                    response=requests.post(f"{BACKEND_URL}/index_pdf",files={"file":(name,payload,"application/pdf")},timeout=180)
                    response.raise_for_status();info=response.json()
                if not info.get("document_id"):raise ValueError("Missing document ID")
                indexed[key]=info
            except (requests.RequestException,KeyError,ValueError):
                st.sidebar.error(f"Could not index {name}. Check the PDF or backend; this file will not be searched.")
                continue
        info=indexed[key]
        label=f"{info.get('filename',name)} · {key[:8]}"
        labels[info["document_id"]]=label
        if st.sidebar.checkbox(label,value=True,key="select_"+key):selected.append(info["document_id"])
        st.sidebar.caption(f"{info['pages']} pages · {info['retrieval']} · {info.get('answer_mode','legacy')}")

st.sidebar.info("Local, ephemeral document indexes. Select one or several. No OCR; page-cited extracts, not generated synthesis.")
st.title("PDF Evidence Assistant")
st.write("Search one PDF or compare evidence across multiple selected documents.")
st.caption(f"{len(selected)} selected · {len(indexed)} indexed")
question=st.text_input("Ask a question",max_chars=500)
if st.button("Search selected PDFs",type="primary"):
    if not selected or not question.strip():
        st.warning("Select at least one successfully indexed PDF and enter a question.")
    else:
        try:
            with st.spinner("Finding evidence in selected documents…"):
                response=requests.post(f"{BACKEND_URL}/ask_many",json={"document_ids":selected,"question":question},timeout=180)
                if response.status_code==404:
                    rebuild_indexes()
                    raise ValueError("At least one document expired. Press Re-index PDFs to retry.")
                response.raise_for_status();data=response.json()
            st.subheader(f"Evidence found in {data['documents_with_evidence']} of {data['documents_searched']} documents")
            for flag in data.get("comparison_flags",[]):
                st.warning(flag["message"])
                for source in flag["sources"]:
                    st.caption(f"{labels.get(source['document_id'],source['filename'])} · Page {source['page']}")
                    st.text(source["quote"])
            for group in data["documents"]:
                with st.container(border=True):
                    st.text(labels.get(group["document_id"],group["filename"]))
                    if group["status"]!="evidence":st.info("No sufficiently matching evidence found in this PDF.")
                    else:
                        st.write(group["answer"])
                        if group.get("answer_span"):st.caption("Model-selected span: "+group["answer_span"])
                        for source in group["sources"]:
                            st.caption(f"Page {source['page']} · Chunk {source['chunk_id']}")
                            with st.expander("Full cited passage"):st.text(source["text"])
            st.caption(f"Backend latency: {data['latency_ms']:.1f} ms · ranked per document, not as one global score")
        except (requests.RequestException,KeyError,ValueError) as err:
            st.error("Request failed or a PDF expired. Re-index PDFs and retry." if not isinstance(err,ValueError) else str(err))
st.button("Re-index PDFs",on_click=rebuild_indexes,help="Rebuild local indexes if they expired or the API restarted.")
