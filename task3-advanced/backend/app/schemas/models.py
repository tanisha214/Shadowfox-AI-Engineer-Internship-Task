from typing import List, Literal, Optional

from pydantic import BaseModel, Field


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=2000)
    top_k: int = Field(default=3, ge=1, le=10)
    history: List[ChatTurn] = []


class SourceDocument(BaseModel):
    content: str
    source: str
    score: float
    page: Optional[int] = None


class QueryResponse(BaseModel):
    answer: str
    sources: List[SourceDocument]
    rewritten_query: str
    grounded: bool


class UploadResponse(BaseModel):
    files_indexed: List[str]
    chunks_added: int
    total_chunks: int


class HealthResponse(BaseModel):
    status: str
    total_chunks: int
