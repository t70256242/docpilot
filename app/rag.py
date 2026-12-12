"""Single-shot RAG: retrieve -> grounded prompt -> cited answer."""

import re
import time
from dataclasses import dataclass, field

from sqlalchemy.ext.asyncio import AsyncSession

from app.llm.base import LLMClient, Message, Usage
from app.observability import metrics
from app.retrieval import RetrievedChunk, Retriever, format_context

NO_ANSWER = "I don't know based on the provided documents."

RAG_SYSTEM_PROMPT = f"""You are DocPilot, a precise assistant that answers questions using ONLY the
numbered context passages you are given.

Rules:
- Every factual sentence must cite its passage(s) inline, like [1] or [2][3].
- If the context does not contain the answer, reply exactly: "{NO_ANSWER}"
- Never use outside knowledge. Never invent citations.
- Be concise: answer in at most 5 sentences unless asked for more detail."""

_CITATION = re.compile(r"\[(\d+)\]")


def build_user_prompt(question: str, chunks: list[RetrievedChunk]) -> str:
    return f"<context>\n{format_context(chunks)}\n</context>\n\nQuestion: {question}"


def extract_citations(answer: str, n_sources: int) -> list[int]:
    """1-based source numbers actually cited, in order, ignoring out-of-range ones."""
    seen: list[int] = []
    for m in _CITATION.finditer(answer):
        i = int(m.group(1))
        if 1 <= i <= n_sources and i not in seen:
            seen.append(i)
    return seen


@dataclass
class RAGResult:
    answer: str
    chunks: list[RetrievedChunk]
    cited: list[int]
    usage: Usage
    model: str
    latency_ms: float
    trace: dict = field(default_factory=dict)


class RAGPipeline:
    def __init__(self, llm: LLMClient, retriever: Retriever):
        self.llm = llm
        self.retriever = retriever

    async def answer(
        self, session: AsyncSession, question: str, top_k: int | None = None
    ) -> RAGResult:
        start = time.perf_counter()
        chunks = await self.retriever.search(session, question, top_k)
        t_retrieval = (time.perf_counter() - start) * 1000

        if not chunks:
            metrics.NO_ANSWER.labels("rag").inc()
            return RAGResult(NO_ANSWER, [], [], Usage(), self.llm.model, t_retrieval)

        messages = [
            Message("system", RAG_SYSTEM_PROMPT),
            Message("user", build_user_prompt(question, chunks)),
        ]
        resp = await self.llm.chat(messages)
        answer = resp.content.strip()
        if NO_ANSWER.lower().rstrip(".") in answer.lower():
            metrics.NO_ANSWER.labels("rag").inc()

        latency = (time.perf_counter() - start) * 1000
        return RAGResult(
            answer=answer,
            chunks=chunks,
            cited=extract_citations(answer, len(chunks)),
            usage=resp.usage,
            model=resp.model,
            latency_ms=latency,
            trace={
                "retrieval_ms": round(t_retrieval, 1),
                "llm_ms": round(latency - t_retrieval, 1),
            },
        )
