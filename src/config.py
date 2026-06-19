"""Shared configuration for the Memory Systems lab.

Reads environment variables (optionally from `.env`) and returns a
fully-populated `LabConfig` instance used by both agents and the benchmark.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

from model_provider import ProviderConfig, normalize_provider

# ──────────────────────────────────────────────
# Config dataclass
# ──────────────────────────────────────────────

@dataclass
class LabConfig:
    """Central configuration shared by agents, benchmarks, and tests."""

    base_dir: Path                     # repo root
    data_dir: Path                     # path to data/ with benchmark JSONs
    state_dir: Path                    # path to state/ for User.md files etc.
    compact_threshold_tokens: int      # trigger compaction when token estimate exceeds this
    compact_keep_messages: int         # number of recent messages to keep after compaction
    model: ProviderConfig              # primary LLM config
    judge_model: ProviderConfig        # judge LLM for quality scoring


# ──────────────────────────────────────────────
# Loader
# ──────────────────────────────────────────────

def _provider_config_from_env(
    prefix_provider: str,
    prefix_model: str,
    default_provider: str = "openai",
    default_model: str = "gpt-4o-mini",
) -> ProviderConfig:
    """Build a ProviderConfig from environment variables."""

    provider = normalize_provider(os.getenv(prefix_provider, default_provider))
    model_name = os.getenv(prefix_model, default_model)
    temperature = float(os.getenv("LLM_TEMPERATURE", "0.3"))

    # Pick the right API key / base_url depending on provider
    api_key: str | None = None
    base_url: str | None = None

    if provider == "openai":
        api_key = os.getenv("OPENAI_API_KEY")
    elif provider == "custom":
        api_key = os.getenv("CUSTOM_API_KEY", os.getenv("OPENAI_API_KEY"))
        base_url = os.getenv("CUSTOM_BASE_URL")
    elif provider == "gemini":
        api_key = os.getenv("GEMINI_API_KEY")
    elif provider == "anthropic":
        api_key = os.getenv("ANTHROPIC_API_KEY")
    elif provider == "ollama":
        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    elif provider == "openrouter":
        api_key = os.getenv("OPENROUTER_API_KEY")

    return ProviderConfig(
        provider=provider,
        model_name=model_name,
        temperature=temperature,
        api_key=api_key,
        base_url=base_url,
    )


def load_config(base_dir: Path | None = None) -> LabConfig:
    """Load environment variables and return a complete LabConfig.

    Steps:
    1. Resolve repo root (caller can override via *base_dir*).
    2. Load `.env` if present.
    3. Create ``state/`` directory on disk.
    4. Build provider configs for both the primary model and judge.
    5. Return a populated LabConfig.
    """

    root = (base_dir or Path(__file__).resolve().parent.parent).resolve()

    # Load .env from repo root (if it exists)
    dotenv_path = root / ".env"
    if dotenv_path.exists():
        load_dotenv(dotenv_path, override=True)

    # Ensure state directory exists
    state_dir = root / "state"
    state_dir.mkdir(parents=True, exist_ok=True)

    # Compact memory defaults
    compact_threshold = int(os.getenv("COMPACT_THRESHOLD_TOKENS", "2000"))
    compact_keep = int(os.getenv("COMPACT_KEEP_MESSAGES", "4"))

    # Provider configs
    model_cfg = _provider_config_from_env("LLM_PROVIDER", "LLM_MODEL")
    judge_cfg = _provider_config_from_env(
        "JUDGE_PROVIDER", "JUDGE_MODEL",
        default_provider="openai",
        default_model="gpt-4o-mini",
    )

    return LabConfig(
        base_dir=root,
        data_dir=root / "data",
        state_dir=state_dir,
        compact_threshold_tokens=compact_threshold,
        compact_keep_messages=compact_keep,
        model=model_cfg,
        judge_model=judge_cfg,
    )
