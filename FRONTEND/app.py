import streamlit as st
import requests

BACKEND_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="AI Document Assistant",
    page_icon="📄",
    layout="wide"
)

# ---------------- Sidebar ----------------
st.sidebar.title("📂 Document Upload")

uploaded_file = st.sidebar.file_uploader(
    "Upload a PDF",
    type=["pdf"]
)

if uploaded_file:
    with st.spinner("Indexing document..."):
        requests.post(
            f"{BACKEND_URL}/index_pdf",
            files={"file": uploaded_file}
        )
    st.sidebar.success("Document indexed successfully!")

st.sidebar.markdown("---")
st.sidebar.info("Built using RAG Architecture")

# ---------------- Main UI ----------------
st.title("🤖 AI Document Assistant")
st.write("Ask questions and get answers directly from your document.")

question = st.text_input("Ask a question")

if st.button("Ask"):
    if not question:
        st.warning("Please enter a question.")
    else:
        with st.spinner("Thinking..."):
            response = requests.post(
                f"{BACKEND_URL}/ask",
                json={"question": question}
            )

        if response.status_code == 200:
            data = response.json()

            st.subheader("💡 Answer")
            st.write(data["answer"])

            st.subheader("📌 Sources")
            for chunk in data["sources"]:
                st.markdown(f"> {chunk}")
        else:
            st.error("Something went wrong.")
