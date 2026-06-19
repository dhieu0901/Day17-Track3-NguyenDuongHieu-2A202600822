"""Model provider abstraction – supports six LLM providers.

Providers: openai, custom, gemini, anthropic, ollama, openrouter.
"""

from __future__ import annotations

from dataclasses import dataclass

# ──────────────────────────────────────────────
# Provider config
# ──────────────────────────────────────────────

@dataclass
class ProviderConfig:
    """Configuration for one LLM provider endpoint."""

    provider: str
    model_name: str
    temperature: float = 0.3
    api_key: str | None = None
    base_url: str | None = None


# ──────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────

_ALIASES: dict[str, str] = {
    "openai": "openai",
    "gpt": "openai",
    "custom": "custom",
    "gemini": "gemini",
    "google": "gemini",
    "anthropic": "anthropic",
    "anthorpic": "anthropic",   # common typo
    "claude": "anthropic",
    "ollama": "ollama",
    "openrouter": "openrouter",
}


def normalize_provider(value: str) -> str:
    """Map common aliases / typos to canonical provider names."""
    canonical = _ALIASES.get(value.strip().lower())
    if canonical is None:
        raise ValueError(
            f"Unknown provider '{value}'. "
            f"Supported: {sorted(set(_ALIASES.values()))}"
        )
    return canonical


def build_chat_model(config: ProviderConfig):
    """Instantiate a LangChain chat model for the selected provider.

    Returns a BaseChatModel ready to be used by agents.
    """
    provider = normalize_provider(config.provider)

    if provider == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model=config.model_name,
            temperature=config.temperature,
            api_key=config.api_key,
        )

    if provider == "custom":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model=config.model_name,
            temperature=config.temperature,
            api_key=config.api_key or "no-key",
            base_url=config.base_url,
        )

    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(
            model=config.model_name,
            temperature=config.temperature,
            google_api_key=config.api_key,
        )

    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(
            model=config.model_name,
            temperature=config.temperature,
            anthropic_api_key=config.api_key,
        )

    if provider == "ollama":
        from langchain_ollama import ChatOllama
        return ChatOllama(
            model=config.model_name,
            temperature=config.temperature,
            base_url=config.base_url or "http://localhost:11434",
        )

    if provider == "openrouter":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model=config.model_name,
            temperature=config.temperature,
            api_key=config.api_key,
            base_url="https://openrouter.ai/api/v1",
        )

    raise ValueError(f"Unsupported provider: {provider}")
