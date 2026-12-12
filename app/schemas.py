"""API request/response models."""

import uuid
from datetime import datetime

from pydantic import BaseModel, Field


class TextDocumentIn(BaseModel):
    title: str = Field(min_length=1, max_length=500)
    text: str = Field(min_length=1)
    source: str | None = None
    metadata: dict = Field(default_factory=dict)


class IngestOut(BaseModel):
    document_id: uuid.UUID
    title: str
    chunks: int
    duplicate: bool


class DocumentOut(BaseModel):
    id: uuid.UUID
    title: str
    source: str | None
    chunks: int
    created_at: datetime


class SearchIn(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=20)


class SourceOut(BaseModel):
    n: int
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    title: str
    content: str
    score: float
    similarity: float
    cited: bool = False


class AskIn(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=20)


class UsageOut(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float


class AskOut(BaseModel):
    query_id: uuid.UUID
    answer: str
    sources: list[SourceOut]
    model: str
    usage: UsageOut
    latency_ms: float


class AgentStepOut(BaseModel):
    tool: str
    arguments: dict
    ok: bool
    latency_ms: float
    output_preview: str


class AgentOut(AskOut):
    steps: list[AgentStepOut]
    hit_step_limit: bool


class FeedbackIn(BaseModel):
    query_id: uuid.UUID
    rating: int = Field(description="+1 (helpful) or -1 (not helpful)")
    comment: str | None = Field(default=None, max_length=2000)
