"""
Streamlit front end for the PDF Knowledge Assistant.

Run:  streamlit run app.py
All retrieval and answering logic lives in kb.py.
"""
import os
from pathlib import Path

import streamlit as st

import kb

SAMPLE_PDF = Path(__file__).parent / "sample_docs" / "halcyon_employee_handbook.pdf"

st.set_page_config(page_title="PDF Knowledge Assistant", page_icon="📄", layout="wide")
st.title("PDF Knowledge Assistant")
st.caption("Ask questions about your PDFs. Answers come only from the documents, with page citations.")


@st.cache_resource(show_spinner="Reading and indexing documents...")
def build_index(docs: tuple[tuple[str, bytes], ...]) -> kb.KnowledgeBase:
    chunks = []
    for name, data in docs:
        chunks.extend(kb.load_pdf(data, name))
    return kb.KnowledgeBase(chunks)


def render_answer(ans: kb.Answer) -> None:
    st.markdown(ans.text)
    if ans.supported:
        st.caption(f"Answered with: {'Gemini' if ans.mode == 'gemini' else 'extractive mode (no LLM)'}")
    if ans.note:
        st.caption(f"Note: {ans.note}")
    if ans.sources:
        label = "Sources" if ans.supported else "Closest passages checked"
        with st.expander(label):
            for i, hit in enumerate(ans.sources, start=1):
                c = hit.chunk
                st.markdown(f"**[{i}] {c.source}, page {c.page}**")
                excerpt = c.text if len(c.text) <= 400 else c.text[:400] + "..."
                st.caption(excerpt)


# ------------------------------------------------------------------ sidebar

with st.sidebar:
    st.header("Documents")
    source = st.radio("Document source", ["Upload PDFs", "Sample handbook"], horizontal=True)
    uploads = st.file_uploader(
        "Upload one or more PDFs",
        type="pdf",
        accept_multiple_files=True,
        disabled=source != "Upload PDFs",
    )

    st.header("Model")
    api_key = st.text_input(
        "Gemini API key (optional)",
        type="password",
        help="Leave empty to use the GEMINI_API_KEY environment variable. "
             "Without a key the assistant answers in extractive mode, with no LLM.",
    )
    model = st.text_input("Gemini model", value=os.getenv("GEMINI_MODEL", kb.DEFAULT_MODEL))
    has_key = bool(api_key or os.getenv("GEMINI_API_KEY"))
    if has_key:
        st.success("Mode: Gemini answers, grounded on retrieved passages")
    else:
        st.info("Mode: extractive (no API key). Answers are the most relevant sentences, cited.")

    if st.button("Clear conversation"):
        st.session_state.messages = []

# ------------------------------------------------------------------ indexing

if source == "Upload PDFs":
    docs = tuple((f.name, f.getvalue()) for f in (uploads or []))
else:
    docs = ((SAMPLE_PDF.name, SAMPLE_PDF.read_bytes()),)

if not docs:
    st.info("Upload a PDF in the sidebar, or choose the sample handbook to try the assistant.")
    st.stop()

try:
    index = build_index(docs)
except kb.DocumentError as exc:
    st.error(str(exc))
    st.stop()
except Exception as exc:  # corrupt or encrypted file
    st.error(f"Could not read the PDF: {exc}")
    st.stop()

st.caption(f"Indexed {len(index.chunks)} passages from: {', '.join(index.sources)}")

# ------------------------------------------------------------------ chat

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        if message["role"] == "user":
            st.markdown(message["content"])
        else:
            render_answer(message["answer"])

question = st.chat_input("Ask a question about your documents")
if question:
    answer = kb.answer_question(index, question, api_key=api_key or None, model=model or None)
    st.session_state.messages.append({"role": "user", "content": question})
    st.session_state.messages.append({"role": "assistant", "answer": answer})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        render_answer(answer)
