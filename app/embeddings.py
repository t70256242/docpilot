"""Embedding providers: OpenAI (batched, retried) and a deterministic hashing fallback."""

import hashlib
import math
from typing import Protocol

from openai import (
    APIConnectionError,
    APITimeoutError,
    AsyncOpenAI,
    InternalServerError,
    RateLimitError,
)
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential_jitter

from app.config import Settings
from app.text import STOPWORDS, words


class Embedder(Protocol):
    dim: int
    model: str

    async def embed(self, texts: list[str]) -> list[list[float]]: ...


class OpenAIEmbedder:
    def __init__(self, model: str, dim: int, api_key: str | None, base_url: str | None, batch: int):
        self.model, self.dim, self._batch = model, dim, batch
        self._client = AsyncOpenAI(api_key=api_key, base_url=base_url, max_retries=0)

    @retry(
        retry=retry_if_exception_type(
            (RateLimitError, APITimeoutError, APIConnectionError, InternalServerError)
        ),
        wait=wait_exponential_jitter(initial=1, max=20),
        stop=stop_after_attempt(4),
        reraise=True,
    )
    async def _embed_batch(self, batch: list[str]) -> list[list[float]]:
        resp = await self._client.embeddings.create(
            model=self.model, input=batch, dimensions=self.dim
        )
        return [d.embedding for d in sorted(resp.data, key=lambda d: d.index)]

    async def embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), self._batch):
            out.extend(await self._embed_batch(texts[i : i + self._batch]))
        return out


class HashingEmbedder:
    """Feature-hashed bag of unigrams + bigrams, L2-normalised.

    Not semantic, but deterministic, free and good enough for lexical retrieval in
    tests, CI and offline demos.
    """

    model = "hashing-v1"

    def __init__(self, dim: int):
        self.dim = dim

    def _vec(self, text: str) -> list[float]:
        toks = [w for w in words(text) if w not in STOPWORDS]
        feats = toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:], strict=False)]
        v = [0.0] * self.dim
        for f in feats:
            h = int.from_bytes(hashlib.blake2b(f.encode(), digest_size=8).digest(), "big")
            v[h % self.dim] += 1.0 if (h >> 63) & 1 else -1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]


def build_embedder(settings: Settings) -> Embedder:
    if settings.embedding_provider == "openai":
        return OpenAIEmbedder(
            settings.embedding_model,
            settings.embedding_dim,
            settings.openai_api_key,
            settings.openai_base_url,
            settings.embedding_batch_size,
        )
    return HashingEmbedder(settings.embedding_dim)
