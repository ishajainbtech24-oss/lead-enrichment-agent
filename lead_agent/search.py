"""Bonus: look up LinkedIn profiles for leaders when the website doesn't link them.

Supports Tavily or SerpAPI (whichever key is set). A result is accepted only if
it is a LinkedIn profile URL whose title contains the person's surname, and it
is preferred when the title also mentions the company. This keeps wrong-person
matches out of the output.
"""

from __future__ import annotations

import logging

import httpx

from .config import Settings
from .models import normalize_linkedin

log = logging.getLogger(__name__)


class LinkedInSearch:
    def __init__(self, settings: Settings, http: httpx.AsyncClient | None = None):
        self.s = settings
        self.http = http or httpx.AsyncClient(timeout=15)
        self.provider = "tavily" if settings.tavily_api_key else "serpapi" if settings.serpapi_api_key else None

    @property
    def enabled(self) -> bool:
        return bool(self.s.enable_search and self.provider)

    async def _results(self, query: str) -> list[tuple[str, str]]:
        if self.provider == "tavily":
            r = await self.http.post(
                "https://api.tavily.com/search",
                headers={"Authorization": f"Bearer {self.s.tavily_api_key}"},
                json={"query": query, "max_results": 5, "include_domains": ["linkedin.com"]},
            )
            r.raise_for_status()
            return [(x.get("url", ""), x.get("title", "")) for x in r.json().get("results", [])]
        r = await self.http.get(
            "https://serpapi.com/search.json",
            params={"engine": "google", "q": query, "num": 5, "api_key": self.s.serpapi_api_key},
        )
        r.raise_for_status()
        return [(x.get("link", ""), x.get("title", "")) for x in r.json().get("organic_results", [])]

    async def find_profile(self, name: str, company: str) -> str | None:
        if not self.enabled:
            return None
        surname = name.split()[-1].lower()
        try:
            results = await self._results(f'"{name}" {company} site:linkedin.com/in')
        except Exception as e:
            log.info("Search failed for %s: %s", name, e)
            return None
        fallback = None
        for url, title in results:
            url = normalize_linkedin(url)
            t = title.lower()
            if not url or surname not in t:
                continue
            if company.lower().split()[0] in t:
                return url
            fallback = fallback or url
        return fallback
