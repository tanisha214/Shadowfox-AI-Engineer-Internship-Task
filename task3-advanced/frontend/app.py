import os

import requests
import streamlit as st

BACKEND = os.getenv("BACKEND_URL", "http://localhost:8000")
st.set_page_config(page_title="Agentic RAG", page_icon="🤖", layout="wide")
st.title("🤖 Agentic RAG Assistant")

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("Documents")
    files = st.file_uploader("PDF, TXT or MD", type=["pdf", "txt", "md"], accept_multiple_files=True)
    top_k = st.slider("Passages after reranking", 1, 6, 3)
    if st.button("Upload & index", type="primary") and files:
        try:
            with st.spinner("Indexing..."):
                r = requests.post(f"{BACKEND}/upload", timeout=300,
                                  files=[("files", (f.name, f.getvalue())) for f in files])
            if r.ok:
                d = r.json()
                st.success(f"Added {d['chunks_added']} chunks ({d['total_chunks']} total)")
            else:
                st.error(r.json().get("detail", r.text))
        except requests.RequestException as e:
            st.error(f"Backend unreachable: {e}")
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

if prompt := st.chat_input("Ask about your documents"):
    history = list(st.session_state.messages)
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Rewriting → retrieving → reranking → generating → grading..."):
                r = requests.post(f"{BACKEND}/query", timeout=120,
                                  json={"query": prompt, "top_k": top_k, "history": history[-6:]})
            if r.ok:
                d = r.json()
                st.markdown(d["answer"])
                st.caption(f"Search query: *{d['rewritten_query']}* · "
                           f"{'✅ grounded' if d['grounded'] else '⚠️ unverified'}")
                with st.expander("Sources"):
                    for i, s in enumerate(d["sources"], 1):
                        pg = f", p.{s['page']}" if s.get("page") else ""
                        st.markdown(f"**[{i}] {s['source']}{pg}** (score {s['score']:.3f})")
                        st.text(s["content"])
                st.session_state.messages.append({"role": "assistant", "content": d["answer"]})
            else:
                st.error(r.json().get("detail", r.text))
        except requests.RequestException as e:
            st.error(f"Backend unreachable: {e}")
