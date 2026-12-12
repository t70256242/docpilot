"""Hybrid retrieval over pgvector: semantic (HNSW cosine) + Postgres full-text, fused with RRF.

Reciprocal Rank Fusion: score(d) = sum over rankers of 1 / (k + rank_r(d)).
It needs no score normalisation, which is why it's the standard way to merge
dense and sparse results.
"""

import time
import uuid
from dataclasses import dataclass

from pgvector.sqlalchemy import Vector
from sqlalchemy import bindparam, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings
from app.embeddings import Embedder
from app.observability import metrics
from app.text import content_words


@dataclass
class RetrievedChunk:
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    title: str
    content: str
    score: float  # fused RRF score (or similarity in vector-only mode)
    similarity: float  # cosine similarity to the query


_HYBRID_SQL = """
WITH semantic AS (
    SELECT id, row_number() OVER (ORDER BY embedding <=> :qvec) AS rank
    FROM chunks
    ORDER BY embedding <=> :qvec
    LIMIT :candidates
),
keyword AS (
    SELECT id, row_number() OVER (ORDER BY ts_rank_cd(tsv, q) DESC) AS rank
    FROM chunks, to_tsquery('english', :tsquery) AS q
    WHERE :tsquery <> '' AND tsv @@ q
    ORDER BY ts_rank_cd(tsv, q) DESC
    LIMIT :candidates
),
fused AS (
    SELECT coalesce(s.id, k.id) AS id,
           coalesce(1.0 / (:rrf_k + s.rank), 0) + coalesce(1.0 / (:rrf_k + k.rank), 0) AS score
    FROM semantic s FULL OUTER JOIN keyword k ON s.id = k.id
)
SELECT c.id, c.document_id, d.title, c.content, f.score,
       1 - (c.embedding <=> :qvec) AS similarity
FROM fused f
JOIN chunks c ON c.id = f.id
JOIN documents d ON d.id = c.document_id
ORDER BY f.score DESC
LIMIT :top_k
"""

_VECTOR_SQL = """
SELECT c.id, c.document_id, d.title, c.content,
       1 - (c.embedding <=> :qvec) AS score,
       1 - (c.embedding <=> :qvec) AS similarity
FROM chunks c JOIN documents d ON d.id = c.document_id
ORDER BY c.embedding <=> :qvec
LIMIT :top_k
"""


def build_tsquery(query: str) -> str:
    """OR together content words. Words are [a-z0-9]+ only, so the string is injection-safe."""
    return " | ".join(sorted(content_words(query)))


class Retriever:
    def __init__(self, embedder: Embedder, settings: Settings):
        self.embedder = embedder
        self.settings = settings

    async def search(
        self, session: AsyncSession, query: str, top_k: int | None = None
    ) -> list[RetrievedChunk]:
        s = self.settings
        top_k = top_k or s.retrieval_top_k
        mode = "hybrid" if s.hybrid_search else "vector"
        start = time.perf_counter()

        [qvec] = await self.embedder.embed([query])
        sql = text(_HYBRID_SQL if s.hybrid_search else _VECTOR_SQL).bindparams(
            bindparam("qvec", type_=Vector(s.embedding_dim))
        )
        params = {"qvec": qvec, "top_k": top_k}
        if s.hybrid_search:
            params |= {
                "candidates": s.retrieval_candidates,
                "tsquery": build_tsquery(query),
                "rrf_k": s.rrf_k,
            }
        rows = (await session.execute(sql, params)).all()

        metrics.RETRIEVAL_LATENCY.labels(mode).observe(time.perf_counter() - start)
        results = [
            RetrievedChunk(
                r.id, r.document_id, r.title, r.content, float(r.score), float(r.similarity)
            )
            for r in rows
        ]
        if results:
            metrics.RETRIEVAL_TOP_SCORE.observe(max(r.similarity for r in results))
        return results


def format_context(chunks: list[RetrievedChunk]) -> str:
    """Numbered context blocks; the model cites them as [n]."""
    return "\n\n".join(f"[{i}] (source: {c.title})\n{c.content}" for i, c in enumerate(chunks, 1))
