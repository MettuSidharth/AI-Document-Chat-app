import hashlib
import os

import requests
import streamlit as st

BACKEND_URL = os.getenv("DOCCHAT_BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")

st.set_page_config(page_title="PDF Evidence Assistant", page_icon="📄", layout="centered")
st.title("PDF Evidence Assistant")
st.write("Ask about one PDF at a time. Read the source passage and check its page number.")


def api(path, **kwargs):
    try:
        response = requests.post(f"{BACKEND_URL}/{path}", timeout=(4, 120), **kwargs)
        response.raise_for_status()
        return response.json()
    except requests.HTTPError as exc:
        try:
            detail = exc.response.json().get("detail")
            st.error(detail if isinstance(detail, str) else "The request was rejected.")
        except ValueError:
            st.error("The backend returned an unexpected error.")
    except (requests.RequestException, ValueError):
        st.error("Couldn't reach the backend. Check that the FastAPI server is running.")
    return None


with st.sidebar:
    st.header("Active document")
    uploaded = st.file_uploader("Choose a text-based PDF", type=["pdf"])
    active = st.session_state.get("document")
    current_key = (
        (uploaded.name, hashlib.sha256(uploaded.getbuffer()).hexdigest()) if uploaded is not None else None
    )
    if active and active["file_key"] != current_key:
        st.session_state.pop("document", None)
        st.session_state.pop("answer", None)
        active = None
    if uploaded is not None and st.button("Index PDF", type="primary"):
        st.session_state.pop("answer", None)
        with st.spinner("Indexing this PDF…"):
            result = api("index_pdf", files={"file": (uploaded.name, uploaded.getvalue(), "application/pdf")})
        if result:
            active = {**result, "file_key": current_key}
            st.session_state["document"] = active
        else:
            st.session_state.pop("document", None)
            active = None
    if active:
        st.success(active["filename"])
        st.caption(f'{active["total_chunks"]} passages · {active["retriever"]} retrieval')
    st.caption("10 MiB and 100 pages maximum. Scanned PDFs need OCR first.")

if not active:
    st.info("Choose a PDF and click Index PDF to start.")
else:
    with st.form("question_form"):
        question = st.text_input("Ask a question", max_chars=600)
        submitted = st.form_submit_button("Find evidence", type="primary")
    if submitted:
        st.session_state.pop("answer", None)
        if len(question.strip()) < 2:
            st.warning("Enter a question first.")
        else:
            with st.spinner("Looking in this PDF…"):
                result = api("ask", json={"document_id": active["document_id"], "question": question})
            if result:
                st.session_state["answer"] = result

    answer = st.session_state.get("answer")
    if answer and answer["status"] == "insufficient_evidence":
        st.info(answer["answer"])
    elif answer:
        st.subheader("Evidence from the PDF")
        st.caption("These are retrieved passages, not an AI-written answer. Check the original page for context.")
        for i, source in enumerate(answer["sources"], 1):
            with st.expander(f'Passage {i} · page {source["page"]}', expanded=i == 1):
                st.text(source["quote"])
