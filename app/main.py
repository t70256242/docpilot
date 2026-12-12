"""FastAPI application factory."""

import time
import uuid
from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app import __version__
from app.api.deps import build_services
from app.api.routes import api, public
from app.config import Settings, get_settings
from app.db import dispose_engine
from app.logging import configure_logging, get_logger
from app.observability import metrics

log = get_logger(__name__)


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level, json=settings.environment != "local")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.services = build_services(settings)
        log.info(
            "startup",
            llm=settings.llm_provider,
            model=settings.llm_model,
            embeddings=settings.embedding_provider,
        )
        yield
        await dispose_engine()

    app = FastAPI(
        title="DocPilot",
        version=__version__,
        description="RAG + agent API over your documents (FastAPI, pgvector, LLM APIs).",
        lifespan=lifespan,
    )

    @app.middleware("http")
    async def observe(request: Request, call_next):
        request_id = request.headers.get("x-request-id", uuid.uuid4().hex)
        structlog.contextvars.bind_contextvars(request_id=request_id)
        start = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            response.headers["x-request-id"] = request_id
            return response
        finally:
            route = request.scope.get("route")
            path = getattr(route, "path", "unmatched")  # template path: bounded label cardinality
            elapsed = time.perf_counter() - start
            metrics.HTTP_REQUESTS.labels(request.method, path, str(status)).inc()
            metrics.HTTP_LATENCY.labels(request.method, path).observe(elapsed)
            if path not in ("/metrics", "/health"):
                log.info(
                    "request",
                    method=request.method,
                    path=path,
                    status=status,
                    latency_ms=round(elapsed * 1000, 1),
                )
            structlog.contextvars.clear_contextvars()

    @app.exception_handler(Exception)
    async def unhandled(request: Request, exc: Exception):
        log.exception("unhandled_error", path=request.url.path)
        return JSONResponse(status_code=500, content={"detail": "Internal server error"})

    app.include_router(public)
    app.include_router(api)
    return app


app = create_app()
