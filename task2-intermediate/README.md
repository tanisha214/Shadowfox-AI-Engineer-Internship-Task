# Task 2 - Document Q&A Assistant (RAG)

## Run
```bash
cd task2-intermediate
pip install -r requirements.txt
cp .env.example .env   # add OPENROUTER_API_KEY
streamlit run app.py
```

## Pipeline
1. **Ingest**: `pypdf` for PDFs (page-aware), plain read for TXT.
2. **Chunk**: `RecursiveCharacterTextSplitter`, `chunk_size=600`, `chunk_overlap=100` (overlap preserves sentences cut at boundaries).
3. **Embed**: `all-MiniLM-L6-v2` (local, free), L2-normalized.
4. **Store/Retrieve**: FAISS `IndexFlatIP` - inner product on normalized vectors = cosine similarity, top-k (default 4).
5. **Answer**: grounding prompt forces answers from context only, else "I cannot find the answer in the provided documents."
6. **Transparency**: "Source Passages" expander shows chunks, file, page and score.

## Error handling
Empty question, no index, unreadable PDFs, API rate limits and timeouts.
