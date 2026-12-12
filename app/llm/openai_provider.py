"""OpenAI (and any OpenAI-compatible server: Ollama, vLLM, LiteLLM...) chat provider."""

import json
import re

from openai import (
    APIConnectionError,
    APITimeoutError,
    AsyncOpenAI,
    InternalServerError,
    RateLimitError,
)
from tenacity import (
    AsyncRetrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential_jitter,
)

from app.llm.base import LLMResponse, Message, ToolCall, ToolSpec, Usage

RETRYABLE = (RateLimitError, APITimeoutError, APIConnectionError, InternalServerError)
_THINK = re.compile(r"<think>.*?</think>", re.S)


def _to_openai(messages: list[Message]) -> list[dict]:
    out: list[dict] = []
    for m in messages:
        if m.role == "tool":
            out.append({"role": "tool", "tool_call_id": m.tool_call_id, "content": m.content})
        elif m.role == "assistant" and m.tool_calls:
            out.append(
                {
                    "role": "assistant",
                    "content": m.content or None,
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {"name": tc.name, "arguments": json.dumps(tc.arguments)},
                        }
                        for tc in m.tool_calls
                    ],
                }
            )
        else:
            out.append({"role": m.role, "content": m.content})
    return out


def strip_thinking(text: str) -> str:
    """Some servers inline reasoning as <think>...</think>; never show it to users."""
    return _THINK.sub("", text).strip()


class OpenAIClient:
    def __init__(
        self,
        model: str,
        api_key: str | None,
        base_url: str | None = None,
        timeout: float = 60.0,
        default_temperature: float = 0.0,
        default_max_tokens: int = 1024,
        max_retries: int = 3,
        reasoning_effort: str | None = None,
    ):
        self.model = model
        # SDK retries off: retries are handled once, below, so they don't multiply.
        self._client = AsyncOpenAI(
            api_key=api_key, base_url=base_url, timeout=timeout, max_retries=0
        )
        self._temperature = default_temperature
        self._max_tokens = default_max_tokens
        self._max_retries = max_retries
        self._reasoning_effort = reasoning_effort

    async def chat(
        self,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        kwargs: dict = {
            "model": self.model,
            "messages": _to_openai(messages),
            "max_completion_tokens": max_tokens or self._max_tokens,
            "temperature": self._temperature if temperature is None else temperature,
        }
        if self._reasoning_effort:
            kwargs["extra_body"] = {"reasoning_effort": self._reasoning_effort}
        if tools:
            kwargs["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters,
                    },
                }
                for t in tools
            ]

        async for attempt in AsyncRetrying(
            retry=retry_if_exception_type(RETRYABLE),
            wait=wait_exponential_jitter(initial=1, max=20),
            stop=stop_after_attempt(self._max_retries + 1),
            reraise=True,
        ):
            with attempt:
                resp = await self._client.chat.completions.create(**kwargs)

        choice = resp.choices[0]
        tool_calls = [
            ToolCall(
                id=tc.id,
                name=tc.function.name,
                arguments=json.loads(tc.function.arguments or "{}"),
            )
            for tc in (choice.message.tool_calls or [])
        ]
        usage = Usage(
            prompt_tokens=resp.usage.prompt_tokens if resp.usage else 0,
            completion_tokens=resp.usage.completion_tokens if resp.usage else 0,
        )
        return LLMResponse(
            content=strip_thinking(choice.message.content or ""),
            tool_calls=tool_calls,
            usage=usage,
            model=resp.model,
            stop_reason=choice.finish_reason,
        )
