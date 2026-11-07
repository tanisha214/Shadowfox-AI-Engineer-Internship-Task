import os

from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from app.core.config import settings

ALLOWED_EXT = {".pdf", ".txt", ".md"}


def extract_pages(path: str, filename: str) -> list[tuple[str, int | None]]:
    ext = os.path.splitext(filename)[1].lower()
    if ext not in ALLOWED_EXT:
        raise ValueError(f"Unsupported file type '{ext}'. Allowed: {sorted(ALLOWED_EXT)}")
    if ext == ".pdf":
        reader = PdfReader(path)
        return [(p.extract_text() or "", i + 1) for i, p in enumerate(reader.pages)]
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return [(f.read(), None)]


def build_chunks(path: str, filename: str) -> list[dict]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap)
    chunks = []
    for text, page in extract_pages(path, filename):
        for piece in splitter.split_text(text):
            if piece.strip():
                chunks.append({"content": piece, "source": filename, "page": page})
    return chunks
