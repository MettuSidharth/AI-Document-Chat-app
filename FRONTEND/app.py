import hashlib
import os
import requests
import streamlit as st

BACKEND_URL=os.getenv("DOCCHAT_BACKEND_URL","http://127.0.0.1:8000")
st.set_page_config(page_title="PDF Evidence Assistant",page_icon="📄",layout="wide")
st.sidebar.title("Document upload")
uploaded_file=st.sidebar.file_uploader("Upload a text PDF",type=["pdf"])
if uploaded_file:
    payload=uploaded_file.getvalue()
    digest=hashlib.sha256(payload).hexdigest()
    if st.session_state.get("digest")!=digest:
        # Never query the previous document while indexing a replacement.
        st.session_state.pop("doc_id",None)
        st.session_state.pop("digest",None)
        try:
            with st.spinner("Indexing document…"):
                response=requests.post(f"{BACKEND_URL}/index_pdf",files={"file":(uploaded_file.name,payload,"application/pdf")},timeout=180)
                response.raise_for_status()
                info=response.json()
            st.session_state.doc_id=info["document_id"]
            st.session_state.digest=digest
            st.session_state.info=info
        except (requests.RequestException,KeyError,ValueError) as exc:
            st.sidebar.error("Indexing failed. Check backend, file type and size, then retry.")
    if st.session_state.get("digest")==digest:
        info=st.session_state.info
        st.sidebar.success(f"Indexed {info['pages']} pages ({info['retrieval']} retrieval, {info.get('answer_mode','legacy')} answer mode).")
else:
    st.session_state.pop("doc_id",None)
    st.session_state.pop("digest",None)

st.sidebar.info("Local, ephemeral document index. No OCR. Extractive answers show page evidence.")
st.title("PDF Evidence Assistant")
st.write("Find a supporting passage in the PDF instead of inventing an answer.")
question=st.text_input("Ask about the document")
if st.button("Ask"):
    if not st.session_state.get("doc_id") or not question.strip():
        st.warning("Upload a document and enter a question.")
    else:
        try:
            with st.spinner("Finding evidence…"):
                response=requests.post(f"{BACKEND_URL}/ask",json={"document_id":st.session_state.doc_id,"question":question},timeout=60)
                if response.status_code==404:
                    st.session_state.pop("doc_id",None);st.session_state.pop("digest",None)
                response.raise_for_status()
                data=response.json()
            st.subheader("Evidence" if data["status"]=="evidence" else "No answer")
            st.write(data["answer"])
            if data.get("answer_span"):st.caption("Model-selected span: "+data["answer_span"])
            for source in data.get("sources",[]):
                st.caption(f"Page {source['page']} · Chunk {source['chunk_id']}")
                st.text(source["quote"])
                with st.expander("Full cited passage"):st.text(source["text"])
            st.caption(f"Backend latency: {data['latency_ms']:.1f} ms")
        except (requests.RequestException,KeyError,ValueError):
            st.error("Request failed or document expired. Re-upload and retry.")
