"""Core RAG logic: parse -> chunk -> embed -> FAISS -> grounded answer."""
import os
from dataclasses import dataclass

import faiss
import numpy as np
from openai import OpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE, CHUNK_OVERLAP = 600, 100

GROUNDING_PROMPT = """Context:
{context}

Question: {question}

Instructions: Answer the question strictly using the provided context. If the answer cannot be found in the context, explicitly state "I cannot find the answer in the provided documents." Do not speculate. Cite passages like [1], [2]."""



@dataclass
class Chunk:
    text: str
    source: str
    page: int | None
    score: float = 0.0


def extract_pages(file_obj, filename: str) -> list[tuple[str, int | None]]:
    ext = os.path.splitext(filename)[1].lower()
    if ext == ".pdf":
        reader = PdfReader(file_obj)
        return [(p.extract_text() or "", i + 1) for i, p in enumerate(reader.pages)]
    if ext == ".txt":
        return [(file_obj.read().decode("utf-8", errors="ignore"), None)]
    raise ValueError(f"Unsupported file type: {ext}")


def chunk_pages(pages, filename: str) -> list[Chunk]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    chunks = []
    for text, page in pages:
        for piece in splitter.split_text(text):
            if piece.strip():
                chunks.append(Chunk(piece, filename, page))
    return chunks


class VectorStore:
    def __init__(self, embedder: SentenceTransformer):
        self.embedder = embedder
        self.index = faiss.IndexFlatIP(embedder.get_sentence_embedding_dimension())
        self.chunks: list[Chunk] = []

    def _embed(self, texts: list[str]) -> np.ndarray:
        return self.embedder.encode(texts, normalize_embeddings=True).astype("float32")

    def add(self, chunks: list[Chunk]) -> None:
        if chunks:
            self.index.add(self._embed([c.text for c in chunks]))
            self.chunks.extend(chunks)

    def search(self, query: str, k: int = 4) -> list[Chunk]:
        if not self.chunks:
            return []
        scores, ids = self.index.search(self._embed([query]), min(k, len(self.chunks)))
        # normalized vectors + inner product == cosine similarity
        return [Chunk(self.chunks[i].text, self.chunks[i].source, self.chunks[i].page, float(s))
                for s, i in zip(scores[0], ids[0]) if i != -1]


def answer(question: str, passages: list[Chunk]) -> str:
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY is not set. Copy .env.example to .env and add your key.")
    context = "\n\n".join(f"[{i}] {c.text}" for i, c in enumerate(passages, 1))
    client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key, timeout=60, max_retries=3)
    resp = client.chat.completions.create(
        model=os.getenv("OPENROUTER_MODEL", "openrouter/free"),
        temperature=0.1,
        messages=[{"role": "user", "content": GROUNDING_PROMPT.format(context=context, question=question)}],
    )
    text = (resp.choices[0].message.content or "").strip() if resp.choices else ""
    return text or "I cannot find the answer in the provided documents."
