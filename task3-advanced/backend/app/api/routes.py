import logging
import os
import tempfile

from fastapi import APIRouter, File, HTTPException, UploadFile
from openai import APIConnectionError, APIStatusError

from app.graph.graph import rag_graph
from app.schemas.models import (HealthResponse, QueryRequest, QueryResponse,
                                SourceDocument, UploadResponse)
from app.services.index import get_index
from app.services.ingestion import ALLOWED_EXT, build_chunks

log = logging.getLogger(__name__)
router = APIRouter()
MAX_UPLOAD_MB = 25


@router.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(status="ok", total_chunks=len(get_index()))


@router.post("/upload", response_model=UploadResponse)
def upload(files: list[UploadFile] = File(...)):
    indexed, added = [], 0
    for f in files:
        ext = os.path.splitext(f.filename or "")[1].lower()
        if ext not in ALLOWED_EXT:
            raise HTTPException(415, f"'{f.filename}': unsupported type. Allowed: {sorted(ALLOWED_EXT)}")
        data = f.file.read()
        if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
            raise HTTPException(413, f"'{f.filename}' exceeds {MAX_UPLOAD_MB} MB.")
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
            tmp.write(data)
            path = tmp.name
        try:
            chunks = build_chunks(path, f.filename)
        except Exception as e:
            raise HTTPException(422, f"Could not parse '{f.filename}': {e}")
        finally:
            os.unlink(path)
        if not chunks:
            raise HTTPException(422, f"No extractable text in '{f.filename}'.")
        added += get_index().add(chunks)
        indexed.append(f.filename)
    return UploadResponse(files_indexed=indexed, chunks_added=added, total_chunks=len(get_index()))


@router.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    if len(get_index()) == 0:
        raise HTTPException(409, "No documents indexed yet. Upload a file first.")
    try:
        state = rag_graph.invoke({
            "query": req.query,
            "top_k": req.top_k,
            "history": [t.model_dump() for t in req.history],
        })
    except APIStatusError as e:
        code = e.status_code
        if code == 429:
            raise HTTPException(429, "OpenRouter rate limit reached (free models have daily limits). Retry later or change OPENROUTER_MODEL.")
        if code == 401:
            raise HTTPException(502, "OpenRouter rejected the API key. Check OPENROUTER_API_KEY in .env.")
        if code == 402:
            raise HTTPException(502, "Not enough OpenRouter credits for this model. Use a ':free' model.")
        if code == 404:
            raise HTTPException(502, "Model not found. Set OPENROUTER_MODEL in .env and restart.")
        if code >= 500:
            raise HTTPException(503, "The model provider is busy (retried automatically). Try again in a moment.")
        log.exception("LLM error")
        raise HTTPException(502, f"LLM provider error ({code}).")
    except APIConnectionError:
        raise HTTPException(504, "Could not reach OpenRouter (network error or timeout).")
    except Exception:
        log.exception("Query failed")
        raise HTTPException(500, "Internal error while answering the query.")
    return QueryResponse(
        answer=state["answer"],
        sources=[SourceDocument(**d) for d in state.get("docs", [])],
        rewritten_query=state.get("rewritten", req.query),
        grounded=state.get("grounded", False),
    )
