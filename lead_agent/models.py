"""Pydantic schemas.

Two layers:
* ``CompanyExtraction`` / ``NavigationDecision`` are what the LLM is asked to
  fill (strict structured output, validated + re-asked on failure).
* ``LeadRecord`` is the final, verified record written to output.json. It is
  built by the pipeline from the LLM output *after* grounding checks.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field, field_validator

EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")
LINKEDIN_RE = re.compile(r"^https?://([a-z]{2,3}\.)?linkedin\.com/(in|pub)/[A-Za-z0-9\-_%]+/?$", re.I)
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])")


def count_sentences(text: str) -> int:
    return len([s for s in _SENTENCE_SPLIT.split(text.strip()) if s])


def normalize_linkedin(url: str | None) -> str | None:
    """Return a canonical https LinkedIn *profile* URL, or None if it isn't one."""
    if not url:
        return None
    url = url.strip().split("?")[0].split("#")[0]
    if url.startswith("linkedin.com") or url.startswith("www.linkedin.com"):
        url = "https://" + url
    url = url.replace("http://", "https://")
    url = re.sub(r"https://([a-z]{2,3}\.)?linkedin\.com", "https://www.linkedin.com", url)
    return url.rstrip("/") if LINKEDIN_RE.match(url) else None


# --------------------------------------------------------------------------
# LLM-facing schemas
# --------------------------------------------------------------------------
class TeamMember(BaseModel):
    name: str = Field(description="Full name exactly as written on the page.")
    title: str | None = Field(default=None, description="Role or job title, e.g. 'Co-founder & CEO'.")
    linkedin_url: str | None = Field(
        default=None,
        description="LinkedIn profile URL ONLY if it literally appears in the provided content. Never guess.",
    )

    @field_validator("linkedin_url", mode="before")
    @classmethod
    def _clean_linkedin(cls, v: str | None) -> str | None:
        return normalize_linkedin(v)


class CompanyExtraction(BaseModel):
    """Structured intelligence about one company, extracted from its own website."""

    company_name: str = Field(description="The company's name.")
    company_overview: str = Field(
        description="Exactly two concise sentences: what the company does and its core product/value."
    )
    target_audience: str = Field(
        description="Who the product is built for (ICP), e.g. 'Developers building backend applications'."
    )
    icp_segments: list[str] = Field(
        default_factory=list,
        max_length=6,
        description="Short list of concrete customer segments or personas mentioned on the site.",
    )
    contact_emails: list[str] = Field(
        default_factory=list,
        description="Generic/public emails (contact@, sales@, support@...) that appear verbatim in the content.",
    )
    key_leadership: list[TeamMember] = Field(
        default_factory=list,
        description="Founders, executives or named team leads that appear in the content. Empty if none.",
    )
    confidence_score: float = Field(
        ge=0.0,
        le=1.0,
        description="Your estimate (0.0-1.0) of how complete and well-supported this extraction is.",
    )
    missing_information: list[str] = Field(
        default_factory=list,
        description="Fields you could not find in the content, e.g. ['leadership', 'contact_emails'].",
    )

    @field_validator("company_overview")
    @classmethod
    def _two_sentences(cls, v: str) -> str:
        v = " ".join(v.split())
        n = count_sentences(v)
        if n > 2:
            # Raising makes Instructor re-ask the model with this message.
            raise ValueError(f"company_overview must be at most 2 sentences, got {n}. Rewrite it in 2 sentences.")
        return v

    @field_validator("contact_emails", mode="before")
    @classmethod
    def _clean_emails(cls, v: list[str] | None) -> list[str]:
        out: list[str] = []
        for e in v or []:
            e = str(e).strip().lower().removeprefix("mailto:")
            if EMAIL_RE.match(e) and e not in out:
                out.append(e)
        return out


class NavigationDecision(BaseModel):
    """The agent's decision about whether to visit more pages."""

    needs_more_pages: bool = Field(description="True if important fields are still missing and a link could help.")
    urls_to_visit: list[str] = Field(
        default_factory=list,
        max_length=3,
        description="Up to 3 URLs, chosen ONLY from the candidate list, most promising first.",
    )
    reasoning: str = Field(description="One sentence explaining the choice.")


# --------------------------------------------------------------------------
# Final output schema
# --------------------------------------------------------------------------
class ContactPoint(BaseModel):
    email: str
    type: Literal["general", "sales", "support", "press", "security", "careers", "partnerships", "other"]
    source: Literal["page_content", "llm"] = "page_content"


class Leader(BaseModel):
    name: str
    title: str | None = None
    linkedin_url: str | None = None
    linkedin_source: Literal["website", "search", None] = None


class PageVisit(BaseModel):
    url: str
    status: int | None = None
    fetch_method: Literal["playwright", "httpx", "none"] = "none"
    title: str | None = None
    clean_chars: int = 0
    error: str | None = None
    discovered_by: Literal["seed", "heuristic", "sitemap", "agent"] = "heuristic"


class Usage(BaseModel):
    llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0
    raw_html_chars: int = 0
    llm_context_chars: int = 0

    @property
    def compression_ratio(self) -> float:
        return round(self.raw_html_chars / self.llm_context_chars, 1) if self.llm_context_chars else 0.0


class LeadRecord(BaseModel):
    domain: str
    status: Literal["success", "partial", "failed"]
    company_name: str | None = None
    company_overview: str | None = None
    target_audience: str | None = None
    icp_segments: list[str] = Field(default_factory=list)
    contact_points: list[ContactPoint] = Field(default_factory=list)
    key_leadership: list[Leader] = Field(default_factory=list)
    data_confidence_score: float = 0.0
    confidence_breakdown: dict[str, float] = Field(default_factory=dict)
    pages_crawled: list[PageVisit] = Field(default_factory=list)
    agent_trace: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list, description="Non-fatal notes, e.g. LLM claims dropped by grounding")
    usage: Usage = Field(default_factory=Usage)
    model: str | None = None
    duration_seconds: float = 0.0
    extracted_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))
