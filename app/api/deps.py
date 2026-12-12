"""Dependency wiring. Services are built once at startup and stored on app.state."""

import secrets
from dataclasses import dataclass

from fastapi import Header, HTTPException, Request, status

from app.agent.orchestrator import Agent
from app.config import Settings
from app.embeddings import Embedder, build_embedder
from app.llm.base import LLMClient
from app.llm.factory import build_llm
from app.observability.instrumented_llm import InstrumentedLLM
from app.rag import RAGPipeline
from app.retrieval import Retriever


@dataclass
class Services:
    settings: Settings
    llm: LLMClient
    embedder: Embedder
    retriever: Retriever
    rag: RAGPipeline
    agent: Agent


def build_services(settings: Settings) -> Services:
    llm = InstrumentedLLM(build_llm(settings), settings)
    embedder = build_embedder(settings)
    retriever = Retriever(embedder, settings)
    return Services(
        settings=settings,
        llm=llm,
        embedder=embedder,
        retriever=retriever,
        rag=RAGPipeline(llm, retriever),
        agent=Agent(llm, retriever, max_steps=settings.agent_max_steps),
    )


def get_services(request: Request) -> Services:
    return request.app.state.services


def require_api_key(request: Request, x_api_key: str | None = Header(default=None)) -> None:
    expected = request.app.state.services.settings.api_key
    if expected and not (x_api_key and secrets.compare_digest(x_api_key, expected)):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid or missing X-API-Key")
