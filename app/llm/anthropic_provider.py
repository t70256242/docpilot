"""Anthropic Claude chat provider (Messages API with tool use)."""

from anthropic import (
    APIConnectionError,
    APITimeoutError,
    AsyncAnthropic,
    InternalServerError,
    RateLimitError,
)
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential_jitter

from app.llm.base import LLMResponse, Message, ToolCall, ToolSpec, Usage

RETRYABLE = (RateLimitError, APITimeoutError, APIConnectionError, InternalServerError)


def _to_anthropic(messages: list[Message]) -> tuple[str, list[dict]]:
    """Split out the system prompt and convert to Anthropic content blocks.

    Consecutive tool results are merged into a single user turn, as the API requires.
    """
    system = "\n\n".join(m.content for m in messages if m.role == "system")
    out: list[dict] = []
    for m in messages:
        if m.role == "system":
            continue
        if m.role == "tool":
            block = {"type": "tool_result", "tool_use_id": m.tool_call_id, "content": m.content}
            if out and out[-1]["role"] == "user" and isinstance(out[-1]["content"], list):
                out[-1]["content"].append(block)
            else:
                out.append({"role": "user", "content": [block]})
        elif m.role == "assistant":
            blocks: list[dict] = []
            if m.content:
                blocks.append({"type": "text", "text": m.content})
            for tc in m.tool_calls:
                blocks.append(
                    {"type": "tool_use", "id": tc.id, "name": tc.name, "input": tc.arguments}
                )
            out.append({"role": "assistant", "content": blocks})
        elif out and out[-1]["role"] == "user":  # roles must alternate: merge into one turn
            prev = out[-1]["content"]
            blocks = prev if isinstance(prev, list) else [{"type": "text", "text": prev}]
            blocks.append({"type": "text", "text": m.content})
            out[-1]["content"] = blocks
        else:
            out.append({"role": "user", "content": m.content})
    return system, out


class AnthropicClient:
    def __init__(
        self,
        model: str,
        api_key: str | None,
        timeout: float = 60.0,
        default_temperature: float = 0.0,
        default_max_tokens: int = 1024,
    ):
        self.model = model
        # SDK retries off: the tenacity decorator below is the single retry layer
        self._client = AsyncAnthropic(api_key=api_key, timeout=timeout, max_retries=0)
        self._temperature = default_temperature
        self._max_tokens = default_max_tokens

    @retry(
        retry=retry_if_exception_type(RETRYABLE),
        wait=wait_exponential_jitter(initial=1, max=20),
        stop=stop_after_attempt(4),
        reraise=True,
    )
    async def chat(
        self,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        system, converted = _to_anthropic(messages)
        kwargs: dict = {
            "model": self.model,
            "messages": converted,
            "max_tokens": max_tokens or self._max_tokens,
            "temperature": self._temperature if temperature is None else temperature,
        }
        if system:
            kwargs["system"] = system
        if tools:
            kwargs["tools"] = [
                {"name": t.name, "description": t.description, "input_schema": t.parameters}
                for t in tools
            ]
        resp = await self._client.messages.create(**kwargs)
        text_parts, tool_calls = [], []
        for block in resp.content:
            if block.type == "text":
                text_parts.append(block.text)
            elif block.type == "tool_use":
                tool_calls.append(ToolCall(id=block.id, name=block.name, arguments=block.input))
        return LLMResponse(
            content="".join(text_parts),
            tool_calls=tool_calls,
            usage=Usage(resp.usage.input_tokens, resp.usage.output_tokens),
            model=resp.model,
            stop_reason=resp.stop_reason,
        )
