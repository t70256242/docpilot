"""Ingestion: text -> chunks -> embeddings -> Postgres. Idempotent by content hash."""

import hashlib
import time
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings
from app.embeddings import Embedder
from app.ingestion.chunking import chunk_text
from app.models import Chunk, Document
from app.observability import metrics


@dataclass
class IngestResult:
    document_id: str
    title: str
    chunks: int
    duplicate: bool


async def ingest_text(
    session: AsyncSession,
    embedder: Embedder,
    settings: Settings,
    *,
    title: str,
    text: str,
    source: str | None = None,
    metadata: dict | None = None,
) -> IngestResult:
    start = time.perf_counter()
    content_hash = hashlib.sha256(text.encode()).hexdigest()
    existing = await session.scalar(select(Document).where(Document.content_hash == content_hash))
    if existing:
        return IngestResult(str(existing.id), existing.title, 0, duplicate=True)

    pieces = chunk_text(text, settings.chunk_size_tokens, settings.chunk_overlap_tokens)
    if not pieces:
        raise ValueError("Document has no extractable text")
    # Prepend the title so each chunk's embedding carries document-level context
    vectors = await embedder.embed([f"{title}\n{p.content}" for p in pieces])

    doc = Document(title=title, source=source, content_hash=content_hash, metadata_=metadata or {})
    doc.chunks = [
        Chunk(chunk_index=p.index, content=p.content, token_count=p.token_count, embedding=v)
        for p, v in zip(pieces, vectors, strict=True)
    ]
    session.add(doc)
    await session.commit()

    metrics.INGESTED_CHUNKS.inc(len(pieces))
    metrics.INGEST_LATENCY.observe(time.perf_counter() - start)
    return IngestResult(str(doc.id), title, len(pieces), duplicate=False)
