"""Deterministic offline LLM.

Lets the whole system (API, RAG, agent loop, eval harness, CI) run with no API key.
It behaves like a very literal model: it calls the search tool first, then answers
by extracting the context sentences that best overlap the question, with citations.
"""

import json
import re
import uuid

from app.llm.base import LLMResponse, Message, ToolCall, ToolSpec, Usage
from app.text import content_words, sentences

CONTEXT_BLOCK = re.compile(r"\[(\d+)\][^\n]*\n(.*?)(?=\n\[\d+\]|\Z)", re.S)


def _approx_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def _best_sentences(
    question: str, context: str, k: int = 2, min_coverage: float = 0.5
) -> list[tuple[str, str]]:
    """Return up to k (sentence, citation) pairs from numbered context blocks.

    Abstains (returns []) unless some sentence covers >= min_coverage of the question's
    content words — a crude stand-in for "the context actually answers this".
    """
    q = content_words(question)
    if not q:
        return []
    scored: list[tuple[float, str, str]] = []
    best_coverage = 0.0
    for num, body in CONTEXT_BLOCK.findall(context):
        for sent in sentences(body):
            words = content_words(sent)
            if not words:
                continue
            overlap = len(q & words)
            if overlap:
                best_coverage = max(best_coverage, overlap / len(q))
                scored.append((overlap / (len(q) ** 0.5 * len(words) ** 0.5), sent, num))
    if best_coverage < min_coverage:
        return []
    scored.sort(key=lambda x: x[0], reverse=True)
    seen, out = set(), []
    for _, sent, num in scored:
        if sent not in seen:
            seen.add(sent)
            out.append((sent, num))
        if len(out) == k:
            break
    return out


class FakeLLMClient:
    def __init__(self, model: str = "fake-llm"):
        self.model = model

    async def chat(
        self,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        prompt_tokens = sum(_approx_tokens(m.content) for m in messages)
        system = " ".join(m.content for m in messages if m.role == "system")
        last_user = next((m for m in reversed(messages) if m.role == "user"), Message("user", ""))

        if "evaluation judge" in system.lower():
            content = self._judge(last_user.content)
            return LLMResponse(
                content, [], Usage(prompt_tokens, _approx_tokens(content)), self.model
            )

        # Agent mode: search first if we have not yet seen any tool results after the question.
        idx = messages.index(last_user)
        has_tool_results = any(m.role == "tool" for m in messages[idx:])
        tool_names = {t.name for t in tools or []}
        if "search_knowledge_base" in tool_names and not has_tool_results:
            call = ToolCall(
                id=f"call_{uuid.uuid4().hex[:8]}",
                name="search_knowledge_base",
                arguments={"query": last_user.content},
            )
            return LLMResponse("", [call], Usage(prompt_tokens, 10), self.model, "tool_use")

        context = "\n".join(m.content for m in messages if m.role == "tool")
        if not context:
            found = re.search(r"<context>(.*?)</context>", last_user.content, re.S)
            context = found.group(1) if found else ""
        question = last_user.content.split("Question:")[-1]
        picks = _best_sentences(question, context)
        if not picks:
            content = "I don't know based on the provided documents."
        else:
            content = " ".join(f"{s} [{n}]" for s, n in picks)
        return LLMResponse(content, [], Usage(prompt_tokens, _approx_tokens(content)), self.model)

    @staticmethod
    def _judge(prompt: str) -> str:
        """Crude lexical judge so eval pipelines run offline. Real runs use a real model."""
        answer = re.search(r"<answer>(.*?)</answer>", prompt, re.S)
        reference = re.search(r"<(context|reference)>(.*?)</\1>", prompt, re.S)
        if not answer or not reference:
            return json.dumps({"score": 0, "reason": "missing fields"})
        if reference.group(1) == "context" and "don't know" in answer.group(1).lower():
            return json.dumps({"score": 1.0, "reason": "abstention is always faithful"})
        a = content_words(answer.group(1))
        r = content_words(reference.group(2))
        score = round(len(a & r) / len(a), 2) if a else 0.0
        return json.dumps({"score": score, "reason": "lexical overlap (fake judge)"})
