"""Task 2 - Document Q&A Assistant (RAG) - Streamlit UI."""
import hashlib

import streamlit as st
from dotenv import load_dotenv
from openai import APIConnectionError, APIStatusError
from sentence_transformers import SentenceTransformer

import rag

load_dotenv()
st.set_page_config(page_title="Document Q&A", page_icon="📄")
st.title("📄 Document Q&A Assistant")


@st.cache_resource(show_spinner="Loading embedding model...")
def get_embedder():
    return SentenceTransformer(rag.EMBED_MODEL)


if "store" not in st.session_state:
    st.session_state.store = rag.VectorStore(get_embedder())
    st.session_state.indexed = set()

with st.sidebar:
    st.header("1. Upload documents")
    files = st.file_uploader("PDF or TXT", type=["pdf", "txt"], accept_multiple_files=True)
    top_k = st.slider("Passages to retrieve (k)", 2, 6, 4)
    if st.button("Index documents", type="primary") and files:
        with st.spinner("Parsing, chunking and embedding..."):
            for f in files:
                digest = hashlib.md5(f.getvalue()).hexdigest()
                if digest in st.session_state.indexed:
                    continue
                try:
                    f.seek(0)
                    pages = rag.extract_pages(f, f.name)
                    chunks = rag.chunk_pages(pages, f.name)
                    if not chunks:
                        st.warning(f"No extractable text in {f.name} (scanned PDF?).")
                        continue
                    st.session_state.store.add(chunks)
                    st.session_state.indexed.add(digest)
                    st.success(f"{f.name}: {len(chunks)} chunks indexed")
                except Exception as e:
                    st.error(f"Failed to read {f.name}: {e}")
    st.caption(f"Chunks in index: {len(st.session_state.store.chunks)}")

st.header("2. Ask a question")
question = st.text_input("Your question")
if st.button("Ask") :
    if not question.strip():
        st.warning("Please enter a question.")
    elif not st.session_state.store.chunks:
        st.warning("Upload and index at least one document first.")
    else:
        try:
            with st.spinner("Searching and answering..."):
                passages = st.session_state.store.search(question, k=top_k)
                reply = rag.answer(question, passages)
            st.markdown("### Answer")
            st.write(reply)
            with st.expander("Source Passages"):
                for i, p in enumerate(passages, 1):
                    loc = f", page {p.page}" if p.page else ""
                    st.markdown(f"**[{i}] {p.source}{loc}** - similarity {p.score:.2f}")
                    st.text(p.text)
        except APIStatusError as e:
            msgs = {429: "Rate limit reached (free models have daily limits). Try again shortly.",
                    401: "OpenRouter rejected the API key. Check OPENROUTER_API_KEY in .env.",
                    402: "Not enough OpenRouter credits - use a ':free' model.",
                    404: "Model not found - set OPENROUTER_MODEL in .env."}
            st.error(msgs.get(e.status_code, f"OpenRouter error ({e.status_code}). Try again in a moment."))
        except APIConnectionError:
            st.error("Could not reach OpenRouter (network error or timeout).")
        except Exception as e:
            st.error(f"Something went wrong: {e}")
