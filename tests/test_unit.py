"""Fast unit tests — no database, no network."""

import json

import pytest

from app.agent.tools import safe_eval
from app.embeddings import HashingEmbedder
from app.ingestion.chunking import chunk_text, count_tokens
from app.llm.anthropic_provider import _to_anthropic
from app.llm.base import Message, ToolCall, ToolSpec
from app.llm.fake import FakeLLMClient
from app.llm.openai_provider import _to_openai
from app.rag import build_user_prompt, extract_citations
from app.retrieval import RetrievedChunk, build_tsquery
from evaluation import metrics as M

# ------------------------------------------------------------------ chunking


def test_chunks_respect_size_and_keep_headings():
    text = "# Title\n\n" + "\n\n".join(f"Paragraph {i}. " + "word " * 40 for i in range(20))
    chunks = chunk_text(text, chunk_size=120, overlap=20)
    assert len(chunks) > 3
    assert all(c.token_count <= 140 for c in chunks)  # small slack for heading prefix
    assert all(c.content.startswith("Title\n") for c in chunks)
    assert [c.index for c in chunks] == list(range(len(chunks)))


def test_chunks_overlap():
    sents = " ".join(f"Sentence number {i} is here." for i in range(200))
    chunks = chunk_text(sents, chunk_size=80, overlap=20)
    first_tail = chunks[0].content.split(". ")[-1]
    assert first_tail.strip(".") in chunks[1].content


def test_chunk_rejects_bad_overlap():
    with pytest.raises(ValueError):
        chunk_text("hello", chunk_size=10, overlap=10)


def test_count_tokens_positive():
    assert count_tokens("hello world") >= 2


# ------------------------------------------------------------------ embeddings


async def test_hashing_embedder_similarity():
    emb = HashingEmbedder(256)
    a, b, c = await emb.embed(["paid annual leave days", "annual leave paid days", "gpu kernels"])
    dot = lambda x, y: sum(i * j for i, j in zip(x, y, strict=True))  # noqa: E731
    assert abs(sum(x * x for x in a) - 1) < 1e-9
    assert dot(a, b) > dot(a, c)


# ------------------------------------------------------------------ retrieval helpers


def test_tsquery_is_sanitised():
    q = build_tsquery("DROP TABLE chunks; -- what's the 'leave' policy?")
    assert ";" not in q and "'" not in q and "-" not in q
    assert "leave" in q and " | " in q


def test_extract_citations_filters_out_of_range():
    assert extract_citations("A [2] B [1][2] C [9]", n_sources=3) == [2, 1]


# ------------------------------------------------------------------ calculator tool


@pytest.mark.parametrize(
    "expr,expected", [("2+3*4", 14), ("(1200 + 1500)", 2700), ("500000/1000*0.10", 50.0)]
)
def test_safe_eval(expr, expected):
    assert safe_eval(expr) == pytest.approx(expected)


@pytest.mark.parametrize("expr", ["__import__('os').system('ls')", "a+1", "2**1000", "[1,2]"])
def test_safe_eval_rejects(expr):
    with pytest.raises((ValueError, SyntaxError)):
        safe_eval(expr)


# ------------------------------------------------------------------ provider message conversion

HISTORY = [
    Message("system", "sys"),
    Message("user", "q"),
    Message(
        "assistant",
        "",
        tool_calls=[
            ToolCall("t1", "search", {"query": "x"}),
            ToolCall("t2", "calc", {"expression": "1+1"}),
        ],
    ),
    Message("tool", "r1", tool_call_id="t1"),
    Message("tool", "r2", tool_call_id="t2"),
    Message("user", "answer now"),
]


def test_openai_conversion():
    out = _to_openai(HISTORY)
    assert out[2]["tool_calls"][0]["function"] == {"name": "search", "arguments": '{"query": "x"}'}
    assert out[3] == {"role": "tool", "tool_call_id": "t1", "content": "r1"}


def test_anthropic_conversion_merges_user_turns():
    system, out = _to_anthropic(HISTORY)
    assert system == "sys"
    roles = [m["role"] for m in out]
    assert roles == ["user", "assistant", "user"]  # strictly alternating
    blocks = out[2]["content"]
    assert [b["type"] for b in blocks] == ["tool_result", "tool_result", "text"]
    assert out[1]["content"][0] == {
        "type": "tool_use",
        "id": "t1",
        "name": "search",
        "input": {"query": "x"},
    }


# ------------------------------------------------------------------ fake LLM


def _chunk(title, content):
    import uuid

    return RetrievedChunk(uuid.uuid4(), uuid.uuid4(), title, content, 1.0, 1.0)


async def test_fake_llm_answers_with_citation():
    llm = FakeLLMClient()
    prompt = build_user_prompt(
        "How many days of annual leave?",
        [
            _chunk("HR", "Employees receive 25 days of annual leave. Offices close at 6pm."),
            _chunk("Ops", "The office has a cat."),
        ],
    )
    resp = await llm.chat([Message("system", "s"), Message("user", prompt)])
    assert "25 days" in resp.content and "[1]" in resp.content


async def test_fake_llm_calls_search_tool_first():
    llm = FakeLLMClient()
    spec = ToolSpec("search_knowledge_base", "d", {"type": "object"})
    resp = await llm.chat([Message("user", "hi there")], tools=[spec])
    assert resp.tool_calls and resp.tool_calls[0].name == "search_knowledge_base"


# ------------------------------------------------------------------ eval metrics


def test_retrieval_metrics():
    assert M.reciprocal_rank(["a", "b", "c"], ["b"]) == 0.5
    assert M.recall_at_k(["a", "b"], ["b", "z"]) == 0.5
    assert M.hit_rate(["x"], ["b"]) == 0.0


def test_generation_metrics():
    assert M.key_fact_recall("You get 25 Days [1]", ["25 days"]) == 1.0
    assert M.is_abstention("I don't know based on the provided documents.")
    assert M.citation_ok("Answer [1]", n_sources=2, answerable=True) == 1.0
    assert M.citation_ok("Answer [3]", n_sources=2, answerable=True) == 0.0
    assert M.citation_ok("No cite", n_sources=2, answerable=True) == 0.0


def test_judge_score_parsing():
    assert M._parse_score('Sure! {"score": 0.8, "reason": "ok"}') == 0.8
    assert M._parse_score(json.dumps({"score": 7})) == 1.0
    assert M._parse_score("garbage") == 0.0


# ------------------------------------------------------------------ OpenAI-compatible client


class _FakeCompletions:
    def __init__(self, fail_times: int = 0):
        self.calls: list[dict] = []
        self.fail_times = fail_times

    async def create(self, **kwargs):
        from types import SimpleNamespace as NS

        import httpx
        from openai import APITimeoutError

        self.calls.append(kwargs)
        if len(self.calls) <= self.fail_times:
            raise APITimeoutError(request=httpx.Request("POST", "http://x"))
        msg = NS(content="<think>hmm</think>Answer [1]", tool_calls=None)
        return NS(
            choices=[NS(message=msg, finish_reason="stop")],
            usage=NS(prompt_tokens=5, completion_tokens=2),
            model="m",
        )


def _client_with(fake: _FakeCompletions, **kw):
    from types import SimpleNamespace as NS

    from app.llm.openai_provider import OpenAIClient

    c = OpenAIClient("m", api_key="x", **kw)
    c._client = NS(chat=NS(completions=fake))
    return c


async def test_reasoning_effort_sent_and_thinking_stripped():
    fake = _FakeCompletions()
    resp = await _client_with(fake, reasoning_effort="none").chat([Message("user", "q")])
    assert fake.calls[0]["extra_body"] == {"reasoning_effort": "none"}
    assert resp.content == "Answer [1]"


async def test_retries_are_bounded_by_setting():
    fake = _FakeCompletions(fail_times=10)
    with pytest.raises(Exception, match="timed out"):
        await _client_with(fake, max_retries=0).chat([Message("user", "q")])
    assert len(fake.calls) == 1  # no retry at all

    fake = _FakeCompletions(fail_times=1)
    c = _client_with(fake, max_retries=1)
    import tenacity

    assert (await c.chat([Message("user", "q")])).content == "Answer [1]"
    assert len(fake.calls) == 2
    assert tenacity  # silence unused import


def test_key_facts_tolerate_formatting_and_alternatives():
    assert M.key_fact_recall("They expire on March 31st [1]", ["31 March|March 31"]) == 1.0
    assert M.key_fact_recall("The trial lasts 14 days", ["14-day|14 days"]) == 1.0
    assert M.key_fact_recall("A budget of 1200 GBP", ["1,200 GBP"]) == 1.0
    assert M.key_fact_recall("A budget of 1,500 GBP", ["1,200 GBP"]) == 0.0


def test_abstention_detects_natural_phrasings():
    assert M.is_abstention("I don't see any information about pets in the documents.")
    assert M.is_abstention("The documents do not mention the CEO.")
    assert not M.is_abstention("Employees get 25 days of leave [1].")


def test_rescore_updates_metrics_without_model(tmp_path):
    from evaluation.run_eval import rescore

    report = {
        "mode": "rag",
        "model": "m",
        "rows": [
            {
                "id": "a",
                "category": "single-hop",
                "answer": "On March 31st [1]",
                "key_fact_recall": 0.0,
                "citation_ok": 1.0,
                "latency_ms": 1,
                "tokens": 1,
            },
            {
                "id": "b",
                "category": "unanswerable",
                "answer": "I don't see any information.",
                "abstained": 0.0,
                "citation_ok": 1.0,
                "latency_ms": 1,
                "tokens": 1,
            },
        ],
    }
    data = [
        {"id": "a", "key_facts": ["31 March|March 31"]},
        {"id": "b", "key_facts": []},
    ]
    out = rescore(report, data)
    assert out["summary"]["key_fact_recall"] == 1.0
    assert out["summary"]["abstained"] == 1.0
