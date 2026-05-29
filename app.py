import os
import tempfile

import streamlit as st
from dotenv import load_dotenv

from document_loader import load_document
from vector_store import create_vector_store
from qa_chain import build_qa_chain, ask_question

load_dotenv()

st.set_page_config(
    page_title="Knowledge Assistant",
    page_icon="🧠",
    layout="centered",
)

st.title("🧠 Personal Knowledge Assistant")
st.caption("Upload a document and chat with it — with memory.")

# ---- Sidebar: Document Upload ----
with st.sidebar:
    st.header("📄 Upload Document")
    uploaded_file = st.file_uploader(
        "Choose a PDF or TXT file",
        type=["pdf", "txt"],
    )

    if uploaded_file and st.button("Process Document", type="primary"):
        with st.spinner("Reading and indexing document..."):
            suffix = ".pdf" if uploaded_file.name.endswith(".pdf") else ".txt"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(uploaded_file.read())
                tmp_path = tmp.name

            chunks = load_document(tmp_path)
            vector_store = create_vector_store(chunks)

            st.session_state.chain = build_qa_chain(vector_store)
            st.session_state.messages = []
            os.unlink(tmp_path)

        st.success(f"✅ Processed {len(chunks)} chunks from {uploaded_file.name}")

# ---- Main: Chat Interface ----
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

if prompt := st.chat_input("Ask anything about your document..."):
    if "chain" not in st.session_state:
        st.error("Please upload and process a document first.")
    else:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.write(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                answer = ask_question(st.session_state.chain, prompt)
            st.write(answer)
            st.session_state.messages.append({"role": "assistant", "content": answer})
