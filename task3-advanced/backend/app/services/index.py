import json
import os
import threading

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from app.core.config import settings


class VectorIndex:
    """FAISS cosine-similarity index (IndexFlatIP on normalized vectors), persisted to disk."""

    def __init__(self):
        os.makedirs(settings.data_dir, exist_ok=True)
        self._idx_path = os.path.join(settings.data_dir, "index.faiss")
        self._docs_path = os.path.join(settings.data_dir, "docs.json")
        self.model = SentenceTransformer(settings.embed_model)
        self.dim = self.model.get_sentence_embedding_dimension()
        self.index = faiss.IndexFlatIP(self.dim)
        self.docs: list[dict] = []
        self.lock = threading.Lock()
        self._load()

    def _embed(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(texts, normalize_embeddings=True).astype("float32")

    def _load(self):
        if os.path.exists(self._idx_path) and os.path.exists(self._docs_path):
            self.index = faiss.read_index(self._idx_path)
            with open(self._docs_path, encoding="utf-8") as f:
                self.docs = json.load(f)

    def _save(self):
        faiss.write_index(self.index, self._idx_path)
        with open(self._docs_path, "w", encoding="utf-8") as f:
            json.dump(self.docs, f)

    def add(self, chunks: list[dict]) -> int:
        if not chunks:
            return 0
        vectors = self._embed([c["content"] for c in chunks])
        with self.lock:
            self.index.add(vectors)
            self.docs.extend(chunks)
            self._save()
        return len(chunks)

    def search(self, query: str, k: int) -> list[dict]:
        if not self.docs:
            return []
        scores, ids = self.index.search(self._embed([query]), min(k, len(self.docs)))
        return [{**self.docs[i], "score": float(s)} for s, i in zip(scores[0], ids[0]) if i != -1]

    def __len__(self):
        return len(self.docs)


_instance: VectorIndex | None = None


def get_index() -> VectorIndex:
    global _instance
    if _instance is None:
        _instance = VectorIndex()
    return _instance
