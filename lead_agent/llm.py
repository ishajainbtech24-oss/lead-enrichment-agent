"""LLM access with strict structured outputs.

Uses Instructor on top of the OpenAI SDK, so the same code works with OpenAI,
Groq, Together, OpenRouter and Ollama (all OpenAI-compatible). Responses are
parsed into Pydantic models; if validation fails (e.g. the overview has 3
sentences), Instructor re-asks the model with the validation error.
Rate limits (429) and transient 5xx errors are retried by the SDK with
exponential backoff, honouring Retry-After.
"""

from __future__ import annotations

import asyncio
import logging
from typing import TypeVar

import instructor
from openai import AsyncOpenAI
from pydantic import BaseModel

from .config import Settings
from .cost import estimate_cost
from .models import Usage

log = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)

EXTRACTION_SYSTEM = """You are a B2B research analyst. You extract company intelligence from website \
content that has already been cleaned into markdown.

Rules:
- Use ONLY the provided content. Never use outside knowledge and never guess.
- company_overview: exactly two concise sentences: what the company does, then its core product/value.
- target_audience: one short phrase naming who the product is built for.
- contact_emails: only addresses that appear verbatim in the content. Prefer generic inboxes \
(contact@, sales@, support@, press@, security@). Exclude personal emails of individuals.
- key_leadership: only people explicitly presented as founders, executives or team leads. Copy \
names and titles as written. Set linkedin_url only when that exact URL appears in the content, \
for example in the PRE-EXTRACTED SIGNALS list. Otherwise use null.
- If something is not in the content, leave it empty and list it in missing_information.
- confidence_score rubric: 0.9+ all fields well supported; 0.6-0.8 overview and audience clear but \
leadership or contacts missing; 0.3-0.5 thin or ambiguous content; below 0.3 almost nothing usable."""

NAVIGATION_SYSTEM = """You are the navigation step of a web research agent. Given what is still \
missing and a list of candidate links from the company's own site, choose up to 3 links most \
likely to contain the missing information (team/leadership pages, about, contact). Only choose \
URLs from the candidate list, exactly as written. If nothing looks useful, set needs_more_pages to false."""


class LLMClient:
    def __init__(self, settings: Settings, concurrency: int = 2, http_client=None):
        self.s = settings
        self.model = settings.resolved_model()
        api_key = settings.resolved_api_key()
        if not api_key:
            raise RuntimeError(
                f"No API key for provider '{settings.llm_provider}'. Set LLM_API_KEY (or "
                f"{settings.llm_provider.upper()}_API_KEY) in .env, or use LLM_PROVIDER=ollama."
            )
        raw = AsyncOpenAI(api_key=api_key, base_url=settings.resolved_base_url(), max_retries=4, timeout=60,
                          http_client=http_client)
        if settings.llm_mode:
            mode = instructor.Mode[settings.llm_mode.upper()]
        else:
            mode = instructor.Mode.JSON if settings.llm_provider == "ollama" else instructor.Mode.TOOLS
        self.client = instructor.from_openai(raw, mode=mode)
        self._sem = asyncio.Semaphore(concurrency)  # keep parallel domains under provider rate limits

    async def structured(self, response_model: type[T], system: str, user: str, usage: Usage) -> T:
        async with self._sem:
            obj, completion = await self.client.chat.completions.create_with_completion(
                model=self.model,
                response_model=response_model,
                max_retries=self.s.llm_max_retries,
                temperature=self.s.llm_temperature,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            )
        u = getattr(completion, "usage", None)
        usage.llm_calls += 1
        if u:
            usage.prompt_tokens += u.prompt_tokens or 0
            usage.completion_tokens += u.completion_tokens or 0
            usage.total_tokens = usage.prompt_tokens + usage.completion_tokens
            usage.estimated_cost_usd = estimate_cost(self.model, usage.prompt_tokens, usage.completion_tokens,
                                                     self.s.price_input_per_m, self.s.price_output_per_m)
        return obj
