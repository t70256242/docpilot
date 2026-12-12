"""HTTP endpoints."""

import uuid

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from sqlalchemy import delete, func, select, text
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.responses import Response

from app.api.deps import Services, get_services, require_api_key
from app.db import get_session
from app.ingestion.loaders import UnsupportedFileType, infer_title, load_text
from app.ingestion.pipeline import ingest_text
from app.models import Chunk, Document, Feedback, QueryLog
from app.observability import metrics
from app.observability.instrumented_llm import estimate_cost
from app.retrieval import RetrievedChunk
from app.schemas import (
    AgentOut,
    AgentStepOut,
    AskIn,
    AskOut,
    DocumentOut,
    FeedbackIn,
    IngestOut,
    SearchIn,
    SourceOut,
    TextDocumentIn,
    UsageOut,
)

public = APIRouter(tags=["ops"])
api = APIRouter(dependencies=[Depends(require_api_key)])

MAX_UPLOAD_BYTES = 20 * 1024 * 1024


# ---------------------------------------------------------------- ops
@public.get("/health")
async def health() -> dict:
    return {"status": "ok"}


@public.get("/ready")
async def ready(session: AsyncSession = Depends(get_session)) -> dict:
    await session.execute(text("SELECT 1"))
    return {"status": "ready"}


@public.get("/metrics", include_in_schema=False)
async def prometheus_metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


# ---------------------------------------------------------------- documents
@api.post("/documents", response_model=IngestOut, status_code=201, tags=["documents"])
async def upload_document(
    file: UploadFile = File(...),
    title: str | None = Form(default=None),
    session: AsyncSession = Depends(get_session),
    svc: Services = Depends(get_services),
) -> IngestOut:
    data = await file.read()
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "File too large (max 20 MB)")
    try:
        content = load_text(file.filename or "upload.txt", data)
    except UnsupportedFileType as exc:
        raise HTTPException(415, str(exc)) from exc
    try:
        res = await ingest_text(
            session,
            svc.embedder,
            svc.settings,
            title=title or infer_title(file.filename or "untitled", content),
            text=content,
            source=file.filename,
        )
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return IngestOut(**res.__dict__)


@api.post("/documents/text", response_model=IngestOut, status_code=201, tags=["documents"])
async def ingest_raw_text(
    body: TextDocumentIn,
    session: AsyncSession = Depends(get_session),
    svc: Services = Depends(get_services),
) -> IngestOut:
    try:
        res = await ingest_text(
            session,
            svc.embedder,
            svc.settings,
            title=body.title,
            text=body.text,
            source=body.source,
            metadata=body.metadata,
        )
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return IngestOut(**res.__dict__)


@api.get("/documents", response_model=list[DocumentOut], tags=["documents"])
async def list_documents(session: AsyncSession = Depends(get_session)) -> list[DocumentOut]:
    rows = (
        await session.execute(
            select(Document, func.count(Chunk.id))
            .join(Chunk, isouter=True)
            .group_by(Document.id)
            .order_by(Document.created_at.desc())
        )
    ).all()
    return [
        DocumentOut(id=d.id, title=d.title, source=d.source, chunks=n, created_at=d.created_at)
        for d, n in rows
    ]


@api.delete("/documents/{document_id}", status_code=204, tags=["documents"])
async def delete_document(document_id: uuid.UUID, session: AsyncSession = Depends(get_session)):
    result = await session.execute(delete(Document).where(Document.id == document_id))
    await session.commit()
    if result.rowcount == 0:
        raise HTTPException(404, "Document not found")
    return Response(status_code=204)


# ---------------------------------------------------------------- retrieval / RAG / agent
def _sources(chunks: list[RetrievedChunk], cited: list[int]) -> list[SourceOut]:
    return [
        SourceOut(
            n=i,
            chunk_id=c.chunk_id,
            document_id=c.document_id,
            title=c.title,
            content=c.content,
            score=c.score,
            similarity=c.similarity,
            cited=i in cited,
        )
        for i, c in enumerate(chunks, 1)
    ]


async def _log_query(
    session: AsyncSession, svc: Services, mode: str, question: str, result
) -> QueryLog:
    chunks = result.chunks if mode == "rag" else result.sources
    cost = estimate_cost(result.usage.prompt_tokens, result.usage.completion_tokens, svc.settings)
    row = QueryLog(
        mode=mode,
        question=question,
        answer=result.answer,
        retrieved_chunk_ids=[c.chunk_id for c in chunks],
        model=result.model,
        prompt_tokens=result.usage.prompt_tokens,
        completion_tokens=result.usage.completion_tokens,
        cost_usd=cost,
        latency_ms=result.latency_ms,
        trace=result.trace,
    )
    session.add(row)
    await session.commit()
    return row


@api.post("/search", response_model=list[SourceOut], tags=["query"])
async def search(
    body: SearchIn,
    session: AsyncSession = Depends(get_session),
    svc: Services = Depends(get_services),
) -> list[SourceOut]:
    return _sources(await svc.retriever.search(session, body.query, body.top_k), [])


@api.post("/ask", response_model=AskOut, tags=["query"])
async def ask(
    body: AskIn,
    session: AsyncSession = Depends(get_session),
    svc: Services = Depends(get_services),
) -> AskOut:
    result = await svc.rag.answer(session, body.question, body.top_k)
    row = await _log_query(session, svc, "rag", body.question, result)
    return AskOut(
        query_id=row.id,
        answer=result.answer,
        sources=_sources(result.chunks, result.cited),
        model=result.model,
        latency_ms=round(result.latency_ms, 1),
        usage=UsageOut(
            prompt_tokens=row.prompt_tokens,
            completion_tokens=row.completion_tokens,
            cost_usd=row.cost_usd,
        ),
    )


@api.post("/agent", response_model=AgentOut, tags=["query"])
async def run_agent(
    body: AskIn,
    session: AsyncSession = Depends(get_session),
    svc: Services = Depends(get_services),
) -> AgentOut:
    result = await svc.agent.run(session, body.question)
    row = await _log_query(session, svc, "agent", body.question, result)
    return AgentOut(
        query_id=row.id,
        answer=result.answer,
        sources=_sources(result.sources, result.cited),
        model=result.model,
        latency_ms=round(result.latency_ms, 1),
        usage=UsageOut(
            prompt_tokens=row.prompt_tokens,
            completion_tokens=row.completion_tokens,
            cost_usd=row.cost_usd,
        ),
        steps=[AgentStepOut(**s) for s in result.trace["steps"]],
        hit_step_limit=result.hit_step_limit,
    )


# ---------------------------------------------------------------- feedback
@api.post("/feedback", status_code=201, tags=["feedback"])
async def feedback(body: FeedbackIn, session: AsyncSession = Depends(get_session)) -> dict:
    if body.rating not in (1, -1):
        raise HTTPException(422, "rating must be 1 or -1")
    if not await session.get(QueryLog, body.query_id):
        raise HTTPException(404, "query_id not found")
    session.add(Feedback(query_id=body.query_id, rating=body.rating, comment=body.comment))
    await session.commit()
    metrics.FEEDBACK.labels("up" if body.rating == 1 else "down").inc()
    return {"status": "recorded"}
