"""The enrichment agent: crawl -> clean -> extract -> (navigate -> re-extract)* -> verify.

Each domain runs inside its own try/except so one failing site can never stop
the batch. The agentic part is a small tool-calling loop: after the first
extraction the LLM sees which fields are missing plus the unvisited links, and
decides which pages (if any) to open next. Every LLM answer is then checked
against the scraped text before it reaches the output ("grounding"), so
invented emails, names or LinkedIn URLs are dropped.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from urllib.parse import urlparse

from . import discovery as disc
from .browser import Fetcher, FetchResult
from .config import Settings
from .llm import EXTRACTION_SYSTEM, NAVIGATION_SYSTEM, LLMClient
from .models import (
    CompanyExtraction,
    ContactPoint,
    Leader,
    LeadRecord,
    NavigationDecision,
    PageVisit,
    count_sentences,
)
from .preprocess import CleanPage, build_context, clean_page
from .search import LinkedInSearch

log = logging.getLogger(__name__)

EMAIL_TYPES = {
    "sales": ("sales", "enterprise", "deals"),
    "support": ("support", "help", "care", "customer"),
    "press": ("press", "media", "pr", "news"),
    "security": ("security", "abuse", "vulnerability", "trust"),
    "careers": ("careers", "jobs", "hr", "talent", "recruiting"),
    "partnerships": ("partners", "partnerships", "bd", "alliances"),
    "general": ("hello", "hi", "contact", "info", "team", "general", "office", "founders"),
}


def email_type(email: str) -> str:
    local = email.split("@")[0].lower()
    for t, prefixes in EMAIL_TYPES.items():
        if any(local == p or re.match(rf"{p}[._\-+0-9]", local) for p in prefixes):
            return t
    return "other"


def clean_domain(raw: str) -> str:
    raw = raw.strip().lower()
    host = urlparse(raw if "//" in raw else "//" + raw).netloc or raw
    return host.split("/")[0].removeprefix("www.")


class EnrichmentAgent:
    def __init__(self, settings: Settings, fetcher: Fetcher, llm: LLMClient | None,
                 search: LinkedInSearch | None = None, dry_run: bool = False):
        self.s = settings
        self.fetcher = fetcher
        self.llm = llm
        self.search = search
        self.dry_run = dry_run or llm is None

    # ------------------------------------------------------------------ public
    async def run(self, domains: list[str]) -> list[LeadRecord]:
        sem = asyncio.Semaphore(self.s.domain_concurrency)

        async def guarded(d: str) -> LeadRecord:
            async with sem:
                return await self.enrich(d)

        return list(await asyncio.gather(*(guarded(d) for d in domains)))

    async def enrich(self, raw_domain: str) -> LeadRecord:
        t0 = time.perf_counter()
        domain = clean_domain(raw_domain)
        rec = LeadRecord(domain=domain, status="failed", model=None if self.dry_run else self.llm.model)
        try:
            await self._enrich(domain, rec)
        except Exception as e:  # last line of defence: never crash the batch
            log.exception("Unexpected failure on %s", domain)
            rec.errors.append(f"unexpected error: {type(e).__name__}: {str(e)[:200]}")
        rec.duration_seconds = round(time.perf_counter() - t0, 2)
        log.info("[%s] %s in %.1fs (confidence %.2f)", domain, rec.status, rec.duration_seconds,
                 rec.data_confidence_score)
        return rec

    # ----------------------------------------------------------------- helpers
    def _trace(self, rec: LeadRecord, msg: str) -> None:
        rec.agent_trace.append(msg)
        log.info("[%s] %s", rec.domain, msg)

    async def _visit(self, url: str, rec: LeadRecord, source: str) -> tuple[FetchResult | None, CleanPage | None]:
        if not await self.fetcher.allowed(url):
            rec.pages_crawled.append(PageVisit(url=url, error="disallowed by robots.txt", discovered_by=source))
            return None, None
        res = await self.fetcher.fetch(url)
        visit = PageVisit(url=res.final_url or url, status=res.status, fetch_method=res.method,
                          error=res.error, discovered_by=source)
        page = None
        if res.ok:
            page = clean_page(res.html, visit.url, self.s.max_chars_per_page)
            visit.title, visit.clean_chars = page.title, len(page.markdown)
            rec.usage.raw_html_chars += page.raw_chars
            if len(page.markdown) < 80 and not page.emails:
                visit.error = "page rendered almost no text"
        rec.pages_crawled.append(visit)
        return res, page

    async def _visit_many(self, cands: list[disc.Candidate], rec: LeadRecord, source: str | None = None):
        sem = asyncio.Semaphore(3)  # be polite to a single host

        async def one(c: disc.Candidate):
            async with sem:
                return c, *(await self._visit(c.url, rec, source or c.source))

        return await asyncio.gather(*(one(c) for c in cands))

    # -------------------------------------------------------------- main flow
    async def _enrich(self, domain: str, rec: LeadRecord) -> None:
        # 1. Homepage (try apex, then www.)
        home_res, home = None, None
        sch = self.s.url_scheme
        for url in (f"{sch}://{domain}", f"{sch}://www.{domain}"):
            home_res, home = await self._visit(url, rec, "seed")
            if home:
                break
        if not home:
            rec.errors.append("homepage could not be fetched: " + (home_res.error if home_res else "robots.txt"))
            return
        self._trace(rec, f"homepage fetched via {home_res.method} ({home.raw_chars:,} raw chars -> "
                         f"{len(home.markdown):,} clean)")
        pages: list[CleanPage] = [home]
        visited = {home.url, f"{sch}://{domain}", f"{sch}://www.{domain}"}

        # 2. Discover subpages: homepage links + sitemap + conventional guesses
        cands = disc.extract_candidates(home_res.html, home.url, domain)
        sitemap = await self.fetcher.get_text(f"{sch}://{domain}/sitemap.xml")
        sm = disc.parse_sitemap(sitemap, domain) if sitemap else []
        found_cats = {c.category for c in cands + sm}
        all_cands = disc.merge(cands, sm, disc.conventional_candidates(home.url, found_cats))
        picks = disc.pick_pages(all_cands, self.s.max_pages_per_domain - 1, visited)
        self._trace(rec, f"discovered {len(cands)} links on homepage, {len(sm)} from sitemap; "
                         f"visiting {[urlparse(c.url).path for c in picks]}")

        for c, res, page in await self._visit_many(picks, rec):
            visited.add(c.url)
            if page:
                pages.append(page)
                visited.add(page.url)
                if res:  # links on subpages feed the agent's later choices
                    all_cands = disc.merge(all_cands, disc.extract_candidates(res.html, page.url, domain))

        # 3. Extract
        extraction = await self._extract(pages, rec)

        # 4. Agentic navigation loop for missing fields
        for step in range(1, self.s.max_agent_steps + 1):
            if self.dry_run or extraction is None:
                break
            missing = self._gaps(extraction)
            remaining = [c for c in all_cands if c.url not in visited][:25]
            if not missing or not remaining:
                break
            decision = await self._navigate(missing, remaining, rec)
            allowed = {c.url for c in remaining}
            chosen = [u for u in (decision.urls_to_visit if decision else []) if u in allowed][:3]
            if not decision or not decision.needs_more_pages or not chosen:
                self._trace(rec, f"agent step {step}: stop ({decision.reasoning if decision else 'no decision'})")
                break
            self._trace(rec, f"agent step {step}: missing {missing}; visiting {chosen} - {decision.reasoning}")
            new = 0
            for c, res, page in await self._visit_many([c for c in remaining if c.url in chosen], rec, "agent"):
                visited.add(c.url)
                if page:
                    pages.append(page)
                    new += 1
            if not new:
                break
            extraction = await self._extract(pages, rec) or extraction

        # 5. Verify, enrich, score
        self._finalize(rec, extraction, pages)
        if self.search and self.search.enabled and rec.key_leadership:
            await self._search_linkedin(rec)
        self._score(rec, extraction)

    async def _extract(self, pages: list[CleanPage], rec: LeadRecord) -> CompanyExtraction | None:
        context = build_context(pages, self.s.max_context_chars)
        rec.usage.llm_context_chars = len(context)
        if self.dry_run:
            return None
        prompt = f"Company domain: {rec.domain}\n\nWebsite content:\n\n{context}"
        try:
            ex = await self.llm.structured(CompanyExtraction, EXTRACTION_SYSTEM, prompt, rec.usage)
            self._trace(rec, f"LLM extraction from {len(pages)} pages ({len(context):,} chars context)")
            return ex
        except Exception as e:
            rec.errors.append(f"LLM extraction failed: {type(e).__name__}: {str(e)[:200]}")
            return None

    async def _navigate(self, missing: list[str], cands: list[disc.Candidate], rec: LeadRecord):
        listing = "\n".join(f"- {c.url} (link text: {c.anchor or 'n/a'}; looks like: {c.category})" for c in cands)
        prompt = f"Company: {rec.domain}\nStill missing: {', '.join(missing)}\n\nCandidate links:\n{listing}"
        try:
            return await self.llm.structured(NavigationDecision, NAVIGATION_SYSTEM, prompt, rec.usage)
        except Exception as e:
            rec.errors.append(f"navigation step failed: {type(e).__name__}")
            return None

    @staticmethod
    def _gaps(ex: CompanyExtraction) -> list[str]:
        gaps = []
        if not ex.key_leadership:
            gaps.append("key leadership / founders")
        if not ex.contact_emails:
            gaps.append("public contact emails")
        return gaps

    # ------------------------------------------------------------ grounding
    def _finalize(self, rec: LeadRecord, ex: CompanyExtraction | None, pages: list[CleanPage]) -> None:
        corpus = "\n".join(p.markdown + " " + p.title + " " + p.description for p in pages).lower()
        page_emails = {e for p in pages for e in p.emails}
        page_li = {u: ctx for p in pages for u, ctx in p.linkedin}
        root = disc.base_domain(rec.domain)

        # Contacts: LLM picks, kept only if they really occur on the site, plus any generic
        # company-domain inbox the regex found that the LLM skipped.
        emails: list[str] = []
        for e in (ex.contact_emails if ex else []):
            if e in page_emails or e in corpus:
                emails.append(e)
            else:
                rec.warnings.append(f"dropped ungrounded email from LLM: {e}")
        for e in sorted(page_emails):
            if e not in emails and e.split("@")[1].endswith(root) and email_type(e) != "other":
                emails.append(e)
        rec.contact_points = [ContactPoint(email=e, type=email_type(e)) for e in emails[:10]]

        if ex is None:  # degraded mode (dry run or LLM failure): deterministic fields only
            home = pages[0]
            rec.company_name = re.split(r"\s[|\-–:]\s", home.title)[0].strip() or rec.domain
            if home.description:
                parts = re.split(r"(?<=[.!?])\s+", home.description)
                rec.company_overview = " ".join(parts[:2])
            rec.key_leadership = []
            return

        rec.company_name = ex.company_name
        rec.company_overview = ex.company_overview
        rec.target_audience = ex.target_audience
        rec.icp_segments = ex.icp_segments

        leaders: list[Leader] = []
        seen_names: set[str] = set()
        for m in ex.key_leadership:
            key = m.name.strip().lower()
            if not key or key in seen_names:
                continue
            if key not in corpus and not any(key in ctx.lower() for ctx in page_li.values()):
                rec.warnings.append(f"dropped ungrounded leader from LLM: {m.name}")
                continue
            seen_names.add(key)
            url = m.linkedin_url if m.linkedin_url in page_li else None
            if not url:  # deterministic join: a LinkedIn link whose card text contains the name
                url = next((u for u, ctx in page_li.items() if key in ctx.lower()), None)
            leaders.append(Leader(name=m.name.strip(), title=m.title, linkedin_url=url,
                                  linkedin_source="website" if url else None))
        rec.key_leadership = leaders[:15]

    async def _search_linkedin(self, rec: LeadRecord) -> None:
        todo = [ld for ld in rec.key_leadership if not ld.linkedin_url][:6]
        results = await asyncio.gather(*(self.search.find_profile(ld.name, rec.company_name or rec.domain)
                                         for ld in todo))
        hits = 0
        for ld, url in zip(todo, results):
            if url:
                ld.linkedin_url, ld.linkedin_source = url, "search"
                hits += 1
        if todo:
            self._trace(rec, f"search: found LinkedIn for {hits}/{len(todo)} leaders not linked on the site")

    # -------------------------------------------------------------- scoring
    def _score(self, rec: LeadRecord, ex: CompanyExtraction | None) -> None:
        ok_pages = [p for p in rec.pages_crawled if p.clean_chars and not p.error]
        cats = {disc.categorize(p.url)[0] for p in ok_pages}
        leaders = rec.key_leadership
        li_ratio = sum(1 for ld in leaders if ld.linkedin_url) / len(leaders) if leaders else 0.0
        b = {
            "overview": 0.20 if rec.company_overview and count_sentences(rec.company_overview) >= 1 else 0.0,
            "target_audience": 0.15 if rec.target_audience else 0.0,
            "contact_points": 0.15 if rec.contact_points else 0.0,
            "leadership": (0.15 if leaders else 0.0) + 0.10 * li_ratio,
            "source_coverage": round(0.10 * min(1.0, len(ok_pages) / 3) * (1.0 if cats & {"about", "team"} else 0.6), 3),
            "llm_self_assessment": round(0.15 * (ex.confidence_score if ex else 0.0), 3),
        }
        rec.confidence_breakdown = {k: round(v, 3) for k, v in b.items()}
        rec.data_confidence_score = round(min(1.0, sum(b.values())), 2)
        if ex and rec.company_overview and rec.target_audience:
            rec.status = "success" if rec.data_confidence_score >= 0.6 else "partial"
        elif rec.company_name or rec.contact_points:
            rec.status = "partial"
        else:
            rec.status = "failed"
