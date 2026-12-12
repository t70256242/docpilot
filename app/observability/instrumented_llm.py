"""Wraps any LLMClient to record latency, tokens, cost and errors — one place, all providers."""

import time

from app.config import Settings
from app.llm.base import LLMClient, LLMResponse, Message, ToolSpec
from app.logging import get_logger
from app.observability import metrics

log = get_logger(__name__)


def estimate_cost(prompt_tokens: int, completion_tokens: int, settings: Settings) -> float:
    return (
        prompt_tokens * settings.price_input_per_mtok
        + completion_tokens * settings.price_output_per_mtok
    ) / 1_000_000


class InstrumentedLLM:
    def __init__(self, inner: LLMClient, settings: Settings):
        self.inner = inner
        self.model = inner.model
        self._settings = settings

    async def chat(
        self,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        start = time.perf_counter()
        try:
            resp = await self.inner.chat(messages, tools, temperature, max_tokens)
        except Exception:
            metrics.LLM_CALLS.labels(self.model, "error").inc()
            log.exception("llm_call_failed", model=self.model)
            raise
        elapsed = time.perf_counter() - start
        cost = estimate_cost(resp.usage.prompt_tokens, resp.usage.completion_tokens, self._settings)
        metrics.LLM_CALLS.labels(self.model, "ok").inc()
        metrics.LLM_LATENCY.labels(self.model).observe(elapsed)
        metrics.LLM_TOKENS.labels(self.model, "prompt").inc(resp.usage.prompt_tokens)
        metrics.LLM_TOKENS.labels(self.model, "completion").inc(resp.usage.completion_tokens)
        metrics.LLM_COST.labels(self.model).inc(cost)
        log.info(
            "llm_call",
            model=self.model,
            latency_ms=round(elapsed * 1000, 1),
            prompt_tokens=resp.usage.prompt_tokens,
            completion_tokens=resp.usage.completion_tokens,
            tool_calls=[tc.name for tc in resp.tool_calls],
        )
        return resp
