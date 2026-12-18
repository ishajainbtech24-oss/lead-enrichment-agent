"""Runtime configuration, loaded from environment variables / a .env file."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

Provider = Literal["openai", "groq", "together", "ollama", "openrouter"]

# OpenAI-compatible base URLs. Every provider below speaks the OpenAI Chat
# Completions protocol, so one client implementation covers all of them.
PROVIDER_BASE_URLS: dict[str, str | None] = {
    "openai": None,  # SDK default
    "groq": "https://api.groq.com/openai/v1",
    "together": "https://api.together.xyz/v1",
    "ollama": "http://localhost:11434/v1",
    "openrouter": "https://openrouter.ai/api/v1",
}

DEFAULT_MODELS: dict[str, str] = {
    "openai": "gpt-4o-mini",
    "groq":  "openai/gpt-oss-120b",
    "together": "meta-llama/Llama-3.3-70B-Instruct-Turbo",
    "ollama": "llama3.1",
    "openrouter": "openai/gpt-4o-mini",
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # --- LLM -----------------------------------------------------------------
    llm_provider: Provider = "openai"
    llm_model: str | None = None
    llm_api_key: str | None = Field(default=None, description="Falls back to OPENAI_API_KEY / GROQ_API_KEY etc.")
    llm_base_url: str | None = None
    llm_temperature: float = 0.0
    llm_max_retries: int = 3  # validation re-asks + transient API errors
    llm_mode: str | None = None  # "tools" (default) or "json" (more reliable on some Groq models)

    openai_api_key: str | None = None
    groq_api_key: str | None = None
    together_api_key: str | None = None
    openrouter_api_key: str | None = None

    # --- Search (bonus: external LinkedIn lookup) ----------------------------
    tavily_api_key: str | None = None
    serpapi_api_key: str | None = None
    enable_search: bool = True

    # --- Crawling ------------------------------------------------------------
    max_pages_per_domain: int = 6
    max_agent_steps: int = 2  # extra LLM-guided navigation rounds
    page_timeout_ms: int = 25_000
    domain_concurrency: int = 3
    respect_robots_txt: bool = True
    url_scheme: str = "https"  # only changed by the offline test-suite (local http fixtures)
    headless: bool = True
    browser_channel: str | None = None  # e.g. "chrome" to use an installed Chrome instead of bundled Chromium
    user_agent: str = (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    )

    # --- Token budget ----------------------------------------------------------
    max_chars_per_page: int = 6_000
    max_context_chars: int = 24_000  # ~6k tokens sent to the LLM per domain
    price_input_per_m: float | None = None   # USD per 1M input tokens (overrides built-in table)
    price_output_per_m: float | None = None  # USD per 1M output tokens

    def resolved_model(self) -> str:
        return self.llm_model or DEFAULT_MODELS[self.llm_provider]

    def resolved_base_url(self) -> str | None:
        return self.llm_base_url or PROVIDER_BASE_URLS[self.llm_provider]

    def resolved_api_key(self) -> str | None:
        if self.llm_api_key:
            return self.llm_api_key
        per_provider = {
            "openai": self.openai_api_key,
            "groq": self.groq_api_key,
            "together": self.together_api_key,
            "openrouter": self.openrouter_api_key,
            "ollama": "ollama",  # Ollama ignores the key but the SDK needs one
        }
        return per_provider.get(self.llm_provider)


@lru_cache
def get_settings() -> Settings:
    return Settings()
