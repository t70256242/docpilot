"""ReAct-style tool-calling agent loop with step budget, error isolation and a full trace."""

import json
import time
from dataclasses import dataclass, field

from sqlalchemy.ext.asyncio import AsyncSession

from app.agent.tools import TOOLS, AgentContext, Tool
from app.llm.base import LLMClient, Message, Usage
from app.logging import get_logger
from app.observability import metrics
from app.rag import NO_ANSWER, extract_citations
from app.retrieval import RetrievedChunk, Retriever

log = get_logger(__name__)

AGENT_SYSTEM_PROMPT = f"""You are DocPilot Agent. You answer questions about the user's documents.

You have tools. Plan briefly, then act:
1. Use search_knowledge_base (several times, with focused queries, for multi-part questions).
2. Use calculator for any arithmetic — never do maths in your head.
3. When you have enough evidence, answer. Cite passages inline as [n] using the numbers the
   search tool returned. Only state facts found in tool results.
If the documents do not contain the answer, reply exactly: "{NO_ANSWER}" """


@dataclass
class AgentStep:
    tool: str
    arguments: dict
    output: str
    ok: bool
    latency_ms: float


@dataclass
class AgentResult:
    answer: str
    steps: list[AgentStep]
    sources: list[RetrievedChunk]
    cited: list[int]
    usage: Usage
    model: str
    latency_ms: float
    hit_step_limit: bool = False
    trace: dict = field(default_factory=dict)


class Agent:
    def __init__(
        self,
        llm: LLMClient,
        retriever: Retriever,
        max_steps: int = 6,
        tools: dict[str, Tool] | None = None,
    ):
        self.llm = llm
        self.retriever = retriever
        self.max_steps = max_steps
        self.tools = tools or TOOLS

    async def _run_tool(self, ctx: AgentContext, name: str, args: dict) -> AgentStep:
        start = time.perf_counter()
        tool = self.tools.get(name)
        try:
            if tool is None:
                raise ValueError(f"Unknown tool '{name}'. Available: {list(self.tools)}")
            output, ok = await tool.handler(ctx, **args), True
        except Exception as exc:  # errors go back to the model so it can recover
            output, ok = f"Tool error: {type(exc).__name__}: {exc}", False
        metrics.TOOL_CALLS.labels(name, "ok" if ok else "error").inc()
        return AgentStep(name, args, output, ok, (time.perf_counter() - start) * 1000)

    async def run(self, session: AsyncSession, question: str) -> AgentResult:
        start = time.perf_counter()
        ctx = AgentContext(session=session, retriever=self.retriever)
        specs = [t.spec for t in self.tools.values()]
        messages = [Message("system", AGENT_SYSTEM_PROMPT), Message("user", question)]
        steps: list[AgentStep] = []
        usage = Usage()
        model = self.llm.model
        answer = ""
        hit_limit = False

        for turn in range(self.max_steps + 1):
            final_turn = turn == self.max_steps
            resp = await self.llm.chat(messages, tools=None if final_turn else specs)
            usage = usage + resp.usage
            model = resp.model
            if not resp.tool_calls or final_turn:
                answer = resp.content.strip()
                hit_limit = final_turn
                break
            messages.append(Message("assistant", resp.content, tool_calls=resp.tool_calls))
            for call in resp.tool_calls:
                step = await self._run_tool(ctx, call.name, call.arguments)
                steps.append(step)
                log.info(
                    "agent_tool", tool=call.name, ok=step.ok, latency_ms=round(step.latency_ms, 1)
                )
                messages.append(Message("tool", step.output, tool_call_id=call.id, name=call.name))
            if turn == self.max_steps - 1:
                messages.append(
                    Message("user", "Step limit reached. Answer now with the evidence you have.")
                )

        if not answer:
            answer = NO_ANSWER
        if NO_ANSWER.lower().rstrip(".") in answer.lower():
            metrics.NO_ANSWER.labels("agent").inc()
        metrics.AGENT_STEPS.observe(len(steps))

        return AgentResult(
            answer=answer,
            steps=steps,
            sources=ctx.sources,
            cited=extract_citations(answer, len(ctx.sources)),
            usage=usage,
            model=model,
            latency_ms=(time.perf_counter() - start) * 1000,
            hit_step_limit=hit_limit,
            trace={
                "steps": [
                    {
                        "tool": s.tool,
                        "arguments": s.arguments,
                        "ok": s.ok,
                        "latency_ms": round(s.latency_ms, 1),
                        "output_preview": s.output[:300],
                    }
                    for s in steps
                ]
            },
        )


def dumps_trace(result: AgentResult) -> str:
    return json.dumps(result.trace, indent=2, default=str)
