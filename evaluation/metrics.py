"""Evaluation metrics: retrieval (hit rate, recall, MRR), generation (key facts, citations,
abstention) and LLM-as-judge (faithfulness, correctness)."""

import json
import re

from app.llm.base import LLMClient, Message

NO_ANSWER_MARKERS = (
    "i don't know",
    "i do not know",
    "not contain",
    "no information",
    "don't see any",
    "do not see any",
    "not mentioned",
    "no mention",
    "doesn't mention",
    "does not mention",
    "do not mention",
    "don't mention",
    "not provided",
    "not specified",
    "not covered",
    "can't find",
    "cannot find",
    "could not find",
    "couldn't find",
    "nothing about",
    "no relevant information",
)

_ORDINAL = re.compile(r"\b(\d+)(st|nd|rd|th)\b")
_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}\b)")


def _norm(s: str) -> str:
    """Lowercase, unify quotes/dashes, drop ordinals (31st -> 31) and thousands separators."""
    s = s.lower().replace("’", "'").replace("‑", "-").replace("-", " ")
    s = _ORDINAL.sub(r"\1", _THOUSANDS.sub("", s))
    return " ".join(s.split())


# ------------------------------------------------------------------ retrieval
def hit_rate(retrieved_titles: list[str], expected: list[str]) -> float:
    return float(any(t in expected for t in retrieved_titles))


def recall_at_k(retrieved_titles: list[str], expected: list[str]) -> float:
    if not expected:
        return 1.0
    return len(set(expected) & set(retrieved_titles)) / len(set(expected))


def reciprocal_rank(retrieved_titles: list[str], expected: list[str]) -> float:
    for i, t in enumerate(retrieved_titles, 1):
        if t in expected:
            return 1.0 / i
    return 0.0


# ------------------------------------------------------------------ generation (deterministic)
def key_fact_recall(answer: str, key_facts: list[str]) -> float:
    """Fraction of key facts present. A fact may list alternatives: "31 March|March 31"."""
    if not key_facts:
        return 1.0
    a = _norm(answer)
    found = sum(any(_norm(alt) in a for alt in fact.split("|")) for fact in key_facts)
    return found / len(key_facts)


def is_abstention(answer: str) -> bool:
    a = _norm(answer)
    return any(m in a for m in NO_ANSWER_MARKERS)


def citation_ok(answer: str, n_sources: int, answerable: bool) -> float:
    """Answerable questions must cite >=1 valid source; no citation may be out of range."""
    cites = [int(c) for c in re.findall(r"\[(\d+)\]", answer)]
    if any(c < 1 or c > n_sources for c in cites):
        return 0.0
    return float(bool(cites)) if answerable else 1.0


# ------------------------------------------------------------------ LLM-as-judge
JUDGE_SYSTEM = """You are an evaluation judge for a retrieval-augmented QA system.
Return ONLY a JSON object: {"score": <float 0..1>, "reason": "<one sentence>"}."""

FAITHFULNESS_PROMPT = """Score how well every claim in the ANSWER is supported by the CONTEXT.
1.0 = every claim supported; 0.5 = some unsupported claims;
0.0 = mostly unsupported or contradicted.
An answer that says it does not know scores 1.0.

<context>
{context}
</context>

<answer>
{answer}
</answer>"""

CORRECTNESS_PROMPT = """Score how well the ANSWER matches the REFERENCE answer to the QUESTION.
1.0 = same facts; 0.5 = partially correct or incomplete; 0.0 = wrong or missing.
Ignore citation markers and wording differences.

Question: {question}

<reference>
{reference}
</reference>

<answer>
{answer}
</answer>"""


def _parse_score(text: str) -> float:
    m = re.search(r"\{.*\}", text, re.S)
    try:
        return max(0.0, min(1.0, float(json.loads(m.group(0))["score"]))) if m else 0.0
    except (ValueError, KeyError, TypeError):
        return 0.0


async def judge(llm: LLMClient, prompt: str) -> float:
    resp = await llm.chat(
        [Message("system", JUDGE_SYSTEM), Message("user", prompt)], temperature=0.0, max_tokens=200
    )
    return _parse_score(resp.content)


async def faithfulness(llm: LLMClient, context: str, answer: str) -> float:
    return await judge(llm, FAITHFULNESS_PROMPT.format(context=context, answer=answer))


async def correctness(llm: LLMClient, question: str, reference: str, answer: str) -> float:
    return await judge(
        llm, CORRECTNESS_PROMPT.format(question=question, reference=reference, answer=answer)
    )
