# DocPilot — production-style RAG + agent service

[![CI / CD](https://github.com/YOUR_USER/docpilot/actions/workflows/ci.yml/badge.svg)](https://github.com/t70256242/docpilot/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-async-009688)
![pgvector](https://img.shields.io/badge/Postgres-pgvector-336791)
![AWS](https://img.shields.io/badge/AWS-ECS%20Fargate%20%7C%20RDS-FF9900)

Ask questions about your documents and get **grounded, cited answers** — either from a single-shot
RAG pipeline or from a **tool-calling agent** that plans multi-step searches and does arithmetic.
Built end-to-end the way an LLM feature ships in production: typed async API, hybrid vector search
in Postgres, provider-agnostic LLM layer, an **evaluation harness that gates CI**, Prometheus
metrics with cost tracking, Docker, and Terraform for AWS.

> Runs fully **offline with no API keys** (deterministic fake LLM + hashing embeddings), so anyone
> can clone it, run the tests and see it work. Flip two env vars to use OpenAI or Anthropic.

## What this project demonstrates

| Area | Where | Highlights |
|---|---|---|
| **Python** | `app/` | Typed, async, dataclasses/Protocols, structured logging, 34 tests |
| **FastAPI** | `app/main.py`, `app/api/` | Async endpoints, DI, Pydantic v2 schemas, API-key auth, request-ID middleware, OpenAPI docs |
| **LLM APIs** | `app/llm/` | One interface over **OpenAI** (and any OpenAI-compatible server, e.g. Ollama/vLLM) and **Anthropic**, tool calling, retries with jittered backoff, token + cost accounting |
| **Embeddings** | `app/embeddings.py` | Batched OpenAI embeddings with configurable dimensions; deterministic fallback for CI |
| **PostgreSQL / pgvector** | `app/models.py`, `migrations/` | HNSW cosine index, generated `tsvector` column + GIN index, Alembic migrations, async SQLAlchemy 2.0 |
| **RAG** | `app/ingestion/`, `app/retrieval.py`, `app/rag.py` | Heading-aware token chunking with overlap, idempotent ingestion, **hybrid search fused with Reciprocal Rank Fusion in one SQL query**, citation-enforcing prompts, abstention |
| **Agent orchestration** | `app/agent/` | ReAct-style tool loop, step budget, tool-error recovery, globally-numbered citations across tool calls, full trace returned and stored |
| **Docker** | `Dockerfile`, `docker-compose.yml` | Multi-stage, non-root, healthcheck, tokenizer baked in; compose stack with Postgres, Prometheus, Grafana |
| **AWS** | `infra/terraform/` | VPC, ECR, **ECS Fargate** behind ALB, **RDS Postgres** (managed secret), Secrets Manager, autoscaling, circuit-breaker rollback, CloudWatch alarms + dashboard, **GitHub OIDC** deploy role |
| **Evaluation** | `evaluation/` | Golden dataset; retrieval (hit rate, recall, MRR), generation (key-fact recall, citation validity, abstention) and **LLM-as-judge** (faithfulness, correctness); `--fail-under` quality gate in CI + nightly real-model eval |
| **Monitoring** | `app/observability/`, `monitoring/` | Prometheus metrics for HTTP, LLM latency/tokens/**USD cost**, retrieval scores, no-answer rate, agent steps, feedback; Grafana dashboard; alert rules; query logs + thumbs-up/down feedback in Postgres |

## Architecture

```mermaid
flowchart LR
    U[Client] -->|/ask /agent /search| API[FastAPI]
    U -->|/documents| API
    U -->|/feedback| API

    subgraph Ingestion
      API --> L[Loaders<br/>md / txt / pdf] --> C[Chunker<br/>heading-aware, overlap] --> E1[Embedder]
    end

    subgraph Retrieval
      E2[Embed query] --> H[(Postgres + pgvector)]
      H -->|HNSW cosine top-N| F[RRF fusion]
      H -->|full-text ts_rank top-N| F
    end

    E1 --> H
    API -->|RAG| R[Grounded prompt + citations] --> LLM[(LLM API<br/>OpenAI / Anthropic)]
    API -->|Agent| A[Tool loop] --> LLM
    A -->|search_knowledge_base| E2
    A -->|calculator / list_documents| T[Tools]
    R --> E2

    API --> M[/metrics/] --> P[Prometheus] --> G[Grafana]
    API --> Q[(query_logs + feedback)]
    Q -.-> EV[Eval harness / CI gate]
```

**Request path (`/ask`)**: embed question → one SQL query runs HNSW vector search and full-text
search, fuses both rankings with RRF → top-k chunks become numbered context → the LLM must cite
`[n]` or abstain → answer, sources (marked `cited`), token usage and **USD cost** are returned and
logged to `query_logs`.

**Agent path (`/agent`)**: the model gets `search_knowledge_base`, `calculator` and
`list_documents` tools. It can search several times with focused queries (multi-hop questions),
compute with the safe AST calculator, then answer. Tool errors are returned to the model instead of
crashing; a step budget forces a final answer.

## Quickstart

### Option A — Docker (whole stack)

```bash
cp .env.example .env            # defaults run offline, no keys needed
docker compose up --build -d
docker compose exec api python -m scripts.ingest data/sample_docs
```

- API docs: http://localhost:8000/docs
- Grafana: http://localhost:3000 (dashboard **DocPilot — RAG & Agent**)
- Prometheus: http://localhost:9090

### Option B — local Python

```bash
python -m venv .venv && source .venv/bin/activate
make install
make db                         # Postgres + pgvector in Docker
cp .env.example .env
make migrate ingest run         # http://localhost:8000/docs
make test                       # 34 tests (unit + integration against real pgvector)
```

### Use a real model

```bash
# OpenAI
LLM_PROVIDER=openai LLM_MODEL=gpt-4.1-mini EMBEDDING_PROVIDER=openai OPENAI_API_KEY=sk-...
# Anthropic for generation (embeddings still via OpenAI or the offline embedder)
LLM_PROVIDER=anthropic LLM_MODEL=claude-haiku-5-5 ANTHROPIC_API_KEY=sk-ant-...
```

**Fully local with Ollama** (no API keys, no cost) — the setup used for the results below:

```bash
ollama pull qwen3.5:4b && ollama pull nomic-embed-text
```
```ini
# .env
LLM_PROVIDER=openai                 # Ollama speaks the OpenAI API
LLM_MODEL=qwen3.5:4b
OPENAI_BASE_URL=http://localhost:11434/v1
OPENAI_API_KEY=ollama               # any non-empty string
LLM_REASONING_EFFORT=none           # disable "thinking": ~10x fewer output tokens
LLM_MAX_RETRIES=0                   # don't re-queue slow local generations
LLM_TIMEOUT_S=600
EMBEDDING_PROVIDER=openai
EMBEDDING_MODEL=nomic-embed-text
EMBEDDING_DIM=768
```

When the API runs in Docker, add `OPENAI_BASE_URL: http://host.docker.internal:11434/v1` under
the `api` service's `environment` in `docker-compose.yml` (inside a container, `localhost` is the
container itself).

> Changing embedding provider/dimension means re-ingesting: vectors from different models aren't
> comparable. Set `EMBEDDING_DIM` before the first migration.

## API

```bash
# Ingest
curl -F file=@data/sample_docs/security_policy.md localhost:8000/documents
curl -X POST localhost:8000/documents/text -H 'content-type: application/json' \
     -d '{"title": "Notes", "text": "..."}'

# RAG answer with citations
curl -X POST localhost:8000/ask -H 'content-type: application/json' \
     -d '{"question": "How quickly must a lost laptop be reported?"}'

# Agent (multi-step + calculator)
curl -X POST localhost:8000/agent -H 'content-type: application/json' \
     -d '{"question": "What is the learning budget plus the home office budget?"}'

# Feedback on any answer
curl -X POST localhost:8000/feedback -H 'content-type: application/json' \
     -d '{"query_id": "<from the answer>", "rating": -1, "comment": "missed the 2nd part"}'
```

Example `/ask` response (trimmed, illustrative values):

```json
{
  "query_id": "6c1d…",
  "answer": "Lost or stolen devices must be reported to security@northwind.example within 1 hour. [1]",
  "sources": [{"n": 1, "title": "Northwind Labs Information Security Policy", "similarity": 0.41, "cited": true}],
  "model": "gpt-4.1-mini",
  "usage": {"prompt_tokens": 612, "completion_tokens": 24, "cost_usd": 0.00028},
  "latency_ms": 840.2
}
```

| Endpoint | Purpose |
|---|---|
| `POST /documents`, `POST /documents/text` | Ingest (idempotent by content hash) |
| `GET /documents`, `DELETE /documents/{id}` | Manage the knowledge base |
| `POST /search` | Retrieval only (debug ranking) |
| `POST /ask` | Single-shot RAG |
| `POST /agent` | Tool-calling agent with trace |
| `POST /feedback` | 👍/👎 on any logged answer |
| `GET /health`, `GET /ready`, `GET /metrics` | Liveness, DB readiness, Prometheus |

## Evaluation

```bash
make eval                                    # RAG, with LLM-as-judge
python -m evaluation.run_eval --mode agent --judge --fail-under correctness=0.75
```

Each run writes `reports/eval_<mode>_<time>.{json,md}` with per-question rows, per-category
breakdowns and a failures list. `--fail-under metric=value` exits non-zero, which is how CI blocks
a merge or deploy when quality regresses.

```bash
python -m evaluation.run_eval --limit 10 --concurrency 1     # quick run: 10 questions across all categories
python -m evaluation.run_eval --rescore reports/eval_rag_<time>.json   # re-grade saved answers, no model calls
```

`--rescore` exists because metrics have bugs too: after fixing a metric or the golden set, saved
answers are re-graded in seconds instead of re-running a slow model.

| Metric | Type | What it catches |
|---|---|---|
| `hit_rate`, `recall`, `mrr` | retrieval | chunking / embedding / ranking regressions |
| `key_fact_recall` | generation, deterministic | answer dropped the actual fact |
| `citation_ok` | generation, deterministic | missing or hallucinated citations |
| `abstained` | generation, deterministic | answering questions the docs can't answer |
| `faithfulness` | LLM-as-judge | claims not supported by retrieved context |
| `correctness` | LLM-as-judge | answer disagrees with the reference |

The golden set (`evaluation/datasets/golden.jsonl`) has single-hop, multi-hop and unanswerable
questions. Two layers of testing:

1. **Every PR** — offline eval with the deterministic fake model. It can't judge language
   quality, but it reliably catches retrieval and pipeline regressions at zero cost.
2. **Nightly** — real LLM + real embeddings + LLM judge (`.github/workflows/nightly-eval.yml`),
   to track model-quality drift.

### Results — qwen3.5:4b via Ollama (CPU) + nomic-embed-text, 20-question golden set

| Metric | RAG | Agent |
|---|---|---|
| Retrieval hit rate / MRR | 1.00 / 1.00 | 1.00 / 1.00 |
| Key-fact recall | 1.00 | 1.00 |
| Citation validity | 1.00 | 1.00 |
| Correct abstention (unanswerable) | 1.00 | 1.00 |
| Correctness (LLM judge) | 0.95 | 0.99 |
| Multi-hop correctness (LLM judge) | 0.75 | **1.00** |
| Avg tokens / question | 582 | 1,695 (~2.9×) |
| Latency p50 (CPU-only) | 70 s | 93 s |

- **Retrieval is solved for this corpus**: hybrid search ranks the right document first every time.
- **The agent pays off only on multi-hop questions**, at ~2.9× the tokens — the classic
  RAG-vs-agent trade-off, measured rather than assumed.
- **The eval separates weak from strong models**: the offline fake model scores key-fact recall
  0.83, abstention 0.50 and citation validity 0.85 on the same set.

Caveats: the judge is the same 4B model (self-graded), so judge scores are indicative only; the
multi-hop and unanswerable categories have 2 questions each; latency reflects CPU inference, so
compare the agent/RAG *ratio* rather than absolute seconds. Reports:
[`reports/eval_rag_20261212T145335_rescored.md`](reports/eval_rag_20261212T145335_rescored.md),
[`reports/eval_agent_20261212T153203_rescored.md`](reports/eval_agent_20261212T153203_rescored.md).

## Monitoring

- **Prometheus metrics** (`/metrics`): HTTP rate/latency/errors by route; LLM calls, latency,
  prompt/completion tokens and **estimated USD spend** per model; retrieval latency and best-chunk
  similarity (a falling median signals knowledge gaps or embedding drift); "I don't know" rate;
  agent steps and tool-call errors; ingestion volume; user feedback.
- **Grafana dashboard** auto-provisioned from `monitoring/grafana/dashboards/docpilot.json`.
- **Alert rules** (`monitoring/alerts.yml`): error rate, p95 latency, LLM errors, spend spike,
  rising no-answer rate, negative-feedback spike.
- **Structured JSON logs** with request IDs (CloudWatch-friendly), one log line per LLM call.
- **Query log + feedback tables** in Postgres: every answer is stored with retrieved chunk IDs,
  tokens, cost, latency and agent trace — the raw material for new eval cases.

## Deploy to AWS

```text
Internet → ALB (public subnets) → ECS Fargate tasks (private subnets) → RDS Postgres 16 + pgvector
                                         │                                (private, encrypted)
                       Secrets Manager (LLM keys, RDS-managed DB password)
                       CloudWatch logs, alarms → SNS email, dashboard
GitHub Actions ──OIDC──► ECR push → new task definition → rolling deploy (auto-rollback)
```

```bash
cd infra/terraform
cp example.tfvars dev.tfvars                       # edit region, email, github repo
terraform init
# 1) create the registry first and push an initial image
terraform apply -var-file=dev.tfvars -target=aws_ecr_repository.api
aws ecr get-login-password | docker login --username AWS --password-stdin <ecr_url>
docker build -t <ecr_url>:latest . && docker push <ecr_url>:latest
# 2) everything else
terraform apply -var-file=dev.tfvars
# 3) add your LLM key
aws secretsmanager put-secret-value --secret-id docpilot-dev/llm \
  --secret-string '{"OPENAI_API_KEY":"sk-...","ANTHROPIC_API_KEY":"","API_KEY":"choose-one"}'
aws ecs update-service --cluster docpilot-dev --service docpilot-dev --force-new-deployment
```

Then set GitHub repository **variables** `AWS_DEPLOY_ROLE_ARN`, `AWS_REGION`, `ECR_REPOSITORY`,
`ECS_CLUSTER`, `ECS_SERVICE` (all printed as Terraform outputs) and every push to `main` that
passes tests + the eval gate is deployed automatically.

Cost note: the default dev setup (1 small Fargate task, db.t4g.micro, 1 NAT gateway, ALB) costs
roughly tens of USD per month — run `terraform destroy` when you're not demoing.
For production you'd add HTTPS (ACM), NAT per AZ, Multi-AZ RDS, WAF, and ship `/metrics` to
Amazon Managed Prometheus via an ADOT collector sidecar.

## Design decisions

- **Postgres + pgvector over a dedicated vector DB** — one system for documents, vectors,
  full-text, logs and feedback; transactional ingestion; joins; fewer moving parts.
- **Hybrid search + RRF** — embeddings miss exact terms (IDs, numbers, product names); keyword
  search misses paraphrases. RRF fuses rankings without having to calibrate incomparable scores.
- **HNSW** rather than IVFFlat — no training step, good recall at low latency, works on an empty
  table.
- **Provider-agnostic LLM interface** — swapping vendors is a config change; instrumentation
  (latency, tokens, cost) lives in one wrapper, not in every provider.
- **Fake LLM + hashing embeddings** — tests and the CI eval gate are deterministic, fast and free.
- **Citations are numbered globally across agent tool calls**, so `[3]` always means the same
  chunk in the final answer.
- **One uvicorn worker per container** — Prometheus client metrics are per-process; scale out with
  ECS tasks instead.

## Project layout

```
app/
  api/            routes, dependency wiring, auth
  agent/          tool definitions + orchestration loop
  ingestion/      loaders, chunking, ingestion pipeline
  llm/            provider interface, OpenAI, Anthropic, fake
  observability/  Prometheus metrics, instrumented LLM wrapper
  embeddings.py   retrieval.py   rag.py   models.py   config.py   main.py
evaluation/       metrics, LLM judge, runner, golden dataset
migrations/       Alembic (pgvector extension, HNSW + GIN indexes)
monitoring/       Prometheus config, alert rules, Grafana provisioning + dashboard
infra/terraform/  AWS: VPC, ECR, RDS, ECS Fargate, ALB, secrets, alarms, GitHub OIDC
tests/            unit tests + integration tests against real pgvector
data/sample_docs/ fictional company docs used by the demo and the eval set
```

## Lessons learned

- **Reasoning models burn tokens silently.** Qwen 3.5 via Ollama "thinks" by default: 900–1,450
  output tokens for ~50-token answers, 3–5 minutes per call on CPU. `reasoning_effort: none`
  fixed it; `completion_tokens` in the structured logs is what exposed it.
- **Retry layers multiply.** The OpenAI SDK's built-in retries stacked on my own tenacity retries:
  one slow call could be attempted up to 12 times, and each retried timeout re-queued the same
  generation on the local server. Now there is exactly one retry layer, configurable per
  environment (`LLM_MAX_RETRIES=0` locally).
- **Evaluate your evaluator.** The first real-model run "failed" 3 questions the model actually got
  right ("March 31st" vs "31 March", "14 days" vs "14-day", a correctly-worded refusal).
  Normalisation, accepted alternatives and `--rescore` fixed the metric, not the model. Exact-match
  checks are cheap but brittle; pairing them with an LLM judge catches what each misses.
- **A deterministic fake model is worth it.** CI runs the full pipeline and eval gate on every PR
  for free, and its scores double as a "weak model" baseline.

## Roadmap / ideas

- Streaming answers (SSE) for `/ask` and `/agent`
- Cross-encoder reranking stage after RRF
- Semantic caching of repeated questions
- Per-tenant document isolation with row-level security
- OpenTelemetry traces (LLM spans) to AWS X-Ray / Langfuse
- Turn 👎 feedback into new golden eval cases automatically
- Harder golden set (more multi-hop / unanswerable cases) and a stronger, independent judge model

## License

MIT
