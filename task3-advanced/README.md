# Task 3 - Production-Style Agentic RAG

FastAPI + LangGraph + FAISS + FlashRank, with a Streamlit UI, fully Dockerized.

## Run
```bash
cp .env.example .env          # add OPENROUTER_API_KEY
docker compose up --build
```
- UI: http://localhost:8501 - API docs: http://localhost:8000/docs

## Architecture
```mermaid
flowchart LR
  UI[Streamlit] -->|/upload /query| API[FastAPI + Pydantic]
  API --> G[LangGraph agent]
  G --> R[Rewrite] --> RT[Retrieve FAISS] --> RR[Rerank FlashRank]
  RR -->|no docs| F[Fallback]
  RR --> GEN[Generate + citations] --> GR[Grade hallucination]
  GR -->|grounded| OUT[Answer]
  GR -->|not grounded, retry| RT
  GR -->|retries exhausted| F
```

## Design decisions
- **Chunking**: 600 chars / 100 overlap, page numbers kept as metadata.
- **Retrieval**: FAISS cosine (normalized inner product) pulls 15 candidates; FlashRank cross-encoder keeps the best `top_k` (default 3). Retry widens candidate pool.
- **Agentic logic**: query rewriting from chat history, conditional routing, LLM groundedness grader, retry then safe fallback.
- **Error handling**: 415/413/422 for bad uploads, 409 when nothing is indexed, 429/502 for LLM errors; reranker failure degrades to vector order.
- **Persistence**: FAISS index + docs saved to a Docker volume.

## Layout
`backend/app/{api,core,schemas,services,graph}` and `frontend/app.py`.
