"""Application settings, loaded from environment variables / .env."""

from functools import lru_cache
from typing import Literal
from urllib.parse import quote_plus

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "docpilot"
    environment: Literal["local", "test", "staging", "production"] = "local"
    log_level: str = "INFO"
    api_key: str | None = Field(
        default=None, description="If set, required in the X-API-Key header"
    )

    # Database: either a full DATABASE_URL, or the parts (used on AWS, where ECS injects the
    # RDS-managed password from Secrets Manager as DB_PASSWORD).
    database_url: str = "postgresql+asyncpg://postgres:postgres@localhost:5432/docpilot"
    db_host: str | None = None
    db_port: int = 5432
    db_name: str = "docpilot"
    db_user: str = "postgres"
    db_password: str | None = None
    db_pool_size: int = 5

    @model_validator(mode="after")
    def _assemble_db_url(self) -> "Settings":
        if self.db_host and self.db_password:
            self.database_url = (
                f"postgresql+asyncpg://{quote_plus(self.db_user)}:{quote_plus(self.db_password)}"
                f"@{self.db_host}:{self.db_port}/{self.db_name}"
            )
        return self

    # LLM
    llm_provider: Literal["openai", "anthropic", "fake"] = "fake"
    llm_model: str = "gpt-4.1-mini"
    llm_temperature: float = 0.0
    llm_max_tokens: int = 1024
    llm_timeout_s: float = 60.0
    # Retries on rate limits / timeouts / 5xx. Use 0 for local models: a retried timeout just
    # queues the same slow generation again.
    llm_max_retries: int = 3
    # "none" disables thinking on reasoning models (Ollama/Qwen 3.x, OpenAI GPT-5.x);
    # unset = provider default.
    llm_reasoning_effort: str | None = None
    openai_api_key: str | None = None
    openai_base_url: str | None = None  # OpenAI-compatible servers (Ollama, vLLM, Azure proxy...)
    anthropic_api_key: str | None = None

    # Embeddings
    embedding_provider: Literal["openai", "fake"] = "fake"
    embedding_model: str = "text-embedding-3-small"
    embedding_dim: int = 1536
    embedding_batch_size: int = 64

    # Chunking / retrieval
    chunk_size_tokens: int = 400
    chunk_overlap_tokens: int = 60
    retrieval_top_k: int = 5
    retrieval_candidates: int = 20
    hybrid_search: bool = True
    rrf_k: int = 60

    # Agent
    agent_max_steps: int = 6

    # Cost tracking (USD per 1M tokens) — set to your model's real prices
    price_input_per_mtok: float = 0.40
    price_output_per_mtok: float = 1.60


@lru_cache
def get_settings() -> Settings:
    return Settings()
