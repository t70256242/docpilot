"""Agent tools. Each tool = JSON-schema spec + async handler. Add new tools to TOOLS."""

import ast
import operator
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.llm.base import ToolSpec
from app.models import Chunk, Document
from app.retrieval import RetrievedChunk, Retriever


@dataclass
class AgentContext:
    session: AsyncSession
    retriever: Retriever
    # All chunks surfaced during the run, numbered globally so citations stay consistent
    sources: list[RetrievedChunk] = field(default_factory=list)

    def register(self, chunk: RetrievedChunk) -> int:
        for i, existing in enumerate(self.sources, 1):
            if existing.chunk_id == chunk.chunk_id:
                return i
        self.sources.append(chunk)
        return len(self.sources)


Handler = Callable[..., Awaitable[str]]


@dataclass
class Tool:
    spec: ToolSpec
    handler: Handler


# --- search_knowledge_base ---------------------------------------------------------------
async def search_knowledge_base(ctx: AgentContext, query: str, top_k: int = 4) -> str:
    chunks = await ctx.retriever.search(ctx.session, query, max(1, min(int(top_k), 10)))
    if not chunks:
        return "No relevant passages found."
    blocks = []
    for c in chunks:
        n = ctx.register(c)
        blocks.append(f"[{n}] (source: {c.title})\n{c.content}")
    return "\n\n".join(blocks)


# --- list_documents -----------------------------------------------------------------------
async def list_documents(ctx: AgentContext) -> str:
    rows = (
        await ctx.session.execute(
            select(Document.title, func.count(Chunk.id))
            .join(Chunk, Chunk.document_id == Document.id, isouter=True)
            .group_by(Document.id)
            .order_by(Document.title)
        )
    ).all()
    if not rows:
        return "The knowledge base is empty."
    return "\n".join(f"- {title} ({n} chunks)" for title, n in rows)


# --- calculator ---------------------------------------------------------------------------
_OPS: dict[type, Callable[..., Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def safe_eval(expression: str) -> float:
    """Evaluate arithmetic without eval(): only numbers and + - * / // % ** are allowed."""

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, int | float):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            right = _eval(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ValueError("exponent too large")
            return _OPS[type(node.op)](_eval(node.left), right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](_eval(node.operand))
        raise ValueError(f"unsupported expression element: {type(node).__name__}")

    return _eval(ast.parse(expression, mode="eval"))


async def calculator(ctx: AgentContext, expression: str) -> str:
    result = safe_eval(expression)
    return str(round(result, 10) if isinstance(result, float) else result)


TOOLS: dict[str, Tool] = {
    "search_knowledge_base": Tool(
        ToolSpec(
            name="search_knowledge_base",
            description=(
                "Search the document knowledge base. Returns numbered passages you must cite "
                "as [n]. Call multiple times with focused queries for multi-part questions."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "A focused search query"},
                    "top_k": {"type": "integer", "minimum": 1, "maximum": 10, "default": 4},
                },
                "required": ["query"],
            },
        ),
        search_knowledge_base,
    ),
    "list_documents": Tool(
        ToolSpec(
            name="list_documents",
            description="List the titles of all documents in the knowledge base.",
            parameters={"type": "object", "properties": {}},
        ),
        list_documents,
    ),
    "calculator": Tool(
        ToolSpec(
            name="calculator",
            description="Evaluate an arithmetic expression, e.g. '(120 * 0.15) + 4'.",
            parameters={
                "type": "object",
                "properties": {"expression": {"type": "string"}},
                "required": ["expression"],
            },
        ),
        calculator,
    ),
}
