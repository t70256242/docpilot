from app.config import Settings
from app.llm.base import LLMClient


def build_llm(settings: Settings) -> LLMClient:
    if settings.llm_provider == "openai":
        from app.llm.openai_provider import OpenAIClient

        return OpenAIClient(
            model=settings.llm_model,
            api_key=settings.openai_api_key,
            base_url=settings.openai_base_url,
            timeout=settings.llm_timeout_s,
            default_temperature=settings.llm_temperature,
            default_max_tokens=settings.llm_max_tokens,
            max_retries=settings.llm_max_retries,
            reasoning_effort=settings.llm_reasoning_effort,
        )
    if settings.llm_provider == "anthropic":
        from app.llm.anthropic_provider import AnthropicClient

        return AnthropicClient(
            model=settings.llm_model,
            api_key=settings.anthropic_api_key,
            timeout=settings.llm_timeout_s,
            default_temperature=settings.llm_temperature,
            default_max_tokens=settings.llm_max_tokens,
        )
    from app.llm.fake import FakeLLMClient

    return FakeLLMClient()
