"""Test configuration.

Unit tests need nothing. Integration tests need Postgres + pgvector:
    export TEST_DATABASE_URL=postgresql+asyncpg://postgres:postgres@localhost:5432/docpilot_test
(docker compose up -d db gives you one; CI uses a pgvector service container.)
"""

import os

# Must be set before any app module reads settings
TEST_DB = os.getenv("TEST_DATABASE_URL")
os.environ.update(
    {
        "DATABASE_URL": TEST_DB or "postgresql+asyncpg://invalid/none",
        "LLM_PROVIDER": "fake",
        "EMBEDDING_PROVIDER": "fake",
        "ENVIRONMENT": "test",
        "LOG_LEVEL": "WARNING",
        "API_KEY": "",
    }
)

from pathlib import Path  # noqa: E402

import httpx  # noqa: E402
import pytest  # noqa: E402
from sqlalchemy import text  # noqa: E402

SAMPLE_DOCS = Path(__file__).parent.parent / "data" / "sample_docs"


def pytest_collection_modifyitems(config, items):
    if TEST_DB:
        return
    skip = pytest.mark.skip(reason="TEST_DATABASE_URL not set")
    for item in items:
        if "integration" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(scope="session")
async def db_schema():
    from app.db import dispose_engine, get_engine
    from app.models import Base

    engine = get_engine()
    async with engine.begin() as conn:
        await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        await conn.run_sync(Base.metadata.drop_all)
        await conn.run_sync(Base.metadata.create_all)
    yield
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)
    await dispose_engine()


@pytest.fixture(scope="session")
async def client(db_schema):
    from app.main import create_app

    app = create_app()
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
            yield c


@pytest.fixture(scope="session")
async def seeded_client(client):
    for path in sorted(SAMPLE_DOCS.glob("*.md")):
        r = await client.post(
            "/documents", files={"file": (path.name, path.read_bytes(), "text/markdown")}
        )
        assert r.status_code == 201, r.text
    return client
