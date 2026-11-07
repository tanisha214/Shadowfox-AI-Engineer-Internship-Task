from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router
from app.services.index import get_index


@asynccontextmanager
async def lifespan(_: FastAPI):
    get_index()  # warm up embedding model + load persisted FAISS index
    yield


app = FastAPI(title="Agentic RAG API", version="1.0.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
app.include_router(router)
