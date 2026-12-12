"""Prometheus metrics: HTTP, LLM tokens/cost/latency, retrieval quality signals."""

from prometheus_client import Counter, Histogram

HTTP_REQUESTS = Counter(
    "docpilot_http_requests_total", "HTTP requests", ["method", "route", "status"]
)
HTTP_LATENCY = Histogram(
    "docpilot_http_request_duration_seconds",
    "HTTP request latency",
    ["method", "route"],
    buckets=(0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30),
)

LLM_CALLS = Counter("docpilot_llm_calls_total", "LLM API calls", ["model", "status"])
LLM_LATENCY = Histogram(
    "docpilot_llm_call_duration_seconds",
    "LLM call latency",
    ["model"],
    buckets=(0.1, 0.25, 0.5, 1, 2, 5, 10, 30, 60),
)
LLM_TOKENS = Counter("docpilot_llm_tokens_total", "LLM tokens", ["model", "kind"])
LLM_COST = Counter("docpilot_llm_cost_usd_total", "Estimated LLM spend in USD", ["model"])

RETRIEVAL_LATENCY = Histogram("docpilot_retrieval_duration_seconds", "Retrieval latency", ["mode"])
RETRIEVAL_TOP_SCORE = Histogram(
    "docpilot_retrieval_top_score",
    "Cosine similarity of the best chunk (low values = likely knowledge gap)",
    buckets=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
)
NO_ANSWER = Counter(
    "docpilot_no_answer_total", "Answers where the model said it did not know", ["mode"]
)
AGENT_STEPS = Histogram(
    "docpilot_agent_steps", "Tool-calling steps per agent run", buckets=(1, 2, 3, 4, 5, 6, 8, 10)
)
TOOL_CALLS = Counter("docpilot_agent_tool_calls_total", "Agent tool calls", ["tool", "status"])

INGESTED_CHUNKS = Counter("docpilot_ingested_chunks_total", "Chunks written to the vector store")
INGEST_LATENCY = Histogram("docpilot_ingest_duration_seconds", "Ingestion latency per document")

FEEDBACK = Counter("docpilot_feedback_total", "User feedback", ["rating"])
