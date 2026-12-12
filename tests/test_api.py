"""Integration tests: real Postgres + pgvector, fake LLM/embeddings, full HTTP stack."""

import pytest

pytestmark = pytest.mark.integration


async def test_health_and_ready(client):
    assert (await client.get("/health")).json() == {"status": "ok"}
    assert (await client.get("/ready")).status_code == 200


async def test_documents_listed(seeded_client):
    docs = (await seeded_client.get("/documents")).json()
    assert len(docs) == 4
    assert all(d["chunks"] > 0 for d in docs)


async def test_duplicate_upload_is_idempotent(seeded_client):
    body = {"title": "dup", "text": "Some unique text about llamas."}
    first = (await seeded_client.post("/documents/text", json=body)).json()
    second = (await seeded_client.post("/documents/text", json=body)).json()
    assert not first["duplicate"] and second["duplicate"]
    assert first["document_id"] == second["document_id"]
    assert (await seeded_client.delete(f"/documents/{first['document_id']}")).status_code == 204


async def test_unsupported_file_type(client):
    r = await client.post(
        "/documents", files={"file": ("x.exe", b"MZ", "application/octet-stream")}
    )
    assert r.status_code == 415


async def test_hybrid_search_ranks_right_document_first(seeded_client):
    r = await seeded_client.post("/search", json={"query": "minimum password length", "top_k": 3})
    hits = r.json()
    assert hits[0]["title"] == "Northwind Labs Information Security Policy"


async def test_ask_returns_cited_grounded_answer(seeded_client):
    r = await seeded_client.post("/ask", json={"question": "How many days of paid annual leave?"})
    body = r.json()
    assert r.status_code == 200
    assert "25 days" in body["answer"]
    assert any(s["cited"] for s in body["sources"])
    assert body["usage"]["prompt_tokens"] > 0


async def test_agent_uses_tools_and_logs_feedback(seeded_client):
    r = await seeded_client.post(
        "/agent", json={"question": "How quickly must lost or stolen devices be reported?"}
    )
    body = r.json()
    assert r.status_code == 200
    assert body["steps"][0]["tool"] == "search_knowledge_base"
    assert "1 hour" in body["answer"]

    fb = await seeded_client.post("/feedback", json={"query_id": body["query_id"], "rating": -1})
    assert fb.status_code == 201
    bad = await seeded_client.post("/feedback", json={"query_id": body["query_id"], "rating": 5})
    assert bad.status_code == 422


async def test_metrics_exposed(seeded_client):
    text = (await seeded_client.get("/metrics")).text
    assert "docpilot_llm_tokens_total" in text
    assert "docpilot_http_request_duration_seconds" in text
