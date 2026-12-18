"""Headless-browser fetching with layered fallbacks.

Strategy per URL:
  1. Playwright (Chromium) renders the page so JS-built content is present.
     Images, fonts and media are blocked to save bandwidth and time.
  2. If the response looks like a bot wall (403/429/503 or a challenge page),
     wait briefly for JS challenges to clear, then try a plain HTTP request.
  3. Transient failures (timeouts, network errors) are retried with backoff.
  4. If the browser cannot start at all, the fetcher degrades to HTTP-only.

``fetch`` never raises: every outcome comes back as a ``FetchResult``.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser

import httpx

from .config import Settings

log = logging.getLogger(__name__)

BLOCK_MARKERS = (
    "cf-challenge",
    "challenge-platform",
    "just a moment...",
    "attention required! | cloudflare",
    "verify you are human",
    "px-captcha",
    "captcha-delivery",
    "access denied",
    "request unsuccessful. incapsula",
)
BLOCKED_RESOURCE_TYPES = {"image", "media", "font"}


@dataclass
class FetchResult:
    url: str
    final_url: str | None = None
    status: int | None = None
    html: str = ""
    method: str = "none"
    error: str | None = None
    blocked: bool = False

    @property
    def ok(self) -> bool:
        return bool(self.html) and self.error is None and (self.status or 200) < 400


def _short(e: Exception) -> str:
    """One-line error text (Playwright errors carry a multi-line call log)."""
    first = (str(e).strip().splitlines() or [""])[0]
    return f"{type(e).__name__}: {first[:160]}"


def looks_blocked(status: int | None, html: str) -> bool:
    if status in (403, 429, 503):
        return True
    head = html[:5000].lower()
    # Only treat markers as a block when the page is small: big real pages can
    # legitimately mention "captcha" or "access denied" in their copy.
    return len(html) < 30_000 and any(m in head for m in BLOCK_MARKERS)


class Fetcher:
    def __init__(self, settings: Settings):
        self.s = settings
        self._pw = None
        self._browser = None
        self._context = None
        self._http: httpx.AsyncClient | None = None
        self._robots: dict[str, RobotFileParser | None] = {}
        self.browser_available = False

    # -- lifecycle ---------------------------------------------------------
    async def __aenter__(self) -> "Fetcher":
        self._http = httpx.AsyncClient(
            follow_redirects=True,
            timeout=httpx.Timeout(self.s.page_timeout_ms / 1000),
            headers={"User-Agent": self.s.user_agent, "Accept-Language": "en-US,en;q=0.9"},
        )
        try:
            from playwright.async_api import async_playwright

            self._pw = await async_playwright().start()
            self._browser = await self._pw.chromium.launch(
                headless=self.s.headless,
                channel=self.s.browser_channel,
                args=["--disable-blink-features=AutomationControlled"],
            )
            self._context = await self._browser.new_context(
                user_agent=self.s.user_agent,
                viewport={"width": 1366, "height": 900},
                locale="en-US",
            )
            await self._context.route("**/*", self._route_filter)
            self.browser_available = True
        except Exception as e:  # missing browser binary, sandbox issues, etc.
            log.warning("Headless browser unavailable (%s). Falling back to HTTP-only fetching.", e)
        return self

    async def __aexit__(self, *exc) -> None:
        for closer in (
            getattr(self._context, "close", None),
            getattr(self._browser, "close", None),
            getattr(self._pw, "stop", None),
            getattr(self._http, "aclose", None),
        ):
            if closer:
                try:
                    await closer()
                except Exception:
                    pass

    @staticmethod
    async def _route_filter(route) -> None:
        if route.request.resource_type in BLOCKED_RESOURCE_TYPES:
            await route.abort()
        else:
            await route.continue_()

    # -- robots.txt -----------------------------------------------------------
    async def allowed(self, url: str) -> bool:
        if not self.s.respect_robots_txt:
            return True
        p = urlparse(url)
        origin = f"{p.scheme}://{p.netloc}"
        if origin not in self._robots:
            rp: RobotFileParser | None = RobotFileParser()
            try:
                r = await self._http.get(origin + "/robots.txt", timeout=8)
                if r.status_code == 200:
                    rp.parse(r.text.splitlines())
                else:
                    rp = None  # no robots.txt -> everything allowed
            except Exception:
                rp = None
            self._robots[origin] = rp
        rp = self._robots[origin]
        return True if rp is None else rp.can_fetch(self.s.user_agent, url)

    async def get_text(self, url: str, timeout: float = 10) -> str | None:
        """Small helper for non-HTML resources (sitemap.xml)."""
        try:
            r = await self._http.get(url, timeout=timeout)
            return r.text if r.status_code == 200 else None
        except Exception:
            return None

    # -- fetching ---------------------------------------------------------------
    async def fetch(self, url: str, attempts: int = 2) -> FetchResult:
        last = FetchResult(url=url, error="not attempted")
        for attempt in range(1, attempts + 1):
            res = await (self._fetch_browser(url) if self.browser_available else self._fetch_http(url))

            if res.blocked:
                # A plain request sometimes passes where a headless browser is challenged.
                if res.method == "playwright":
                    alt = await self._fetch_http(url)
                    if alt.ok and not alt.blocked:
                        return alt
                res.error = res.error or "blocked by anti-bot protection"
                return res
            if res.status == 404 or (res.status and 400 <= res.status < 500 and res.status != 429):
                res.error = res.error or f"HTTP {res.status}"
                return res  # client errors are not worth retrying
            if res.ok:
                return res

            last = res
            if attempt < attempts:
                backoff = 1.5 * attempt
                log.info("Retrying %s in %.1fs (%s)", url, backoff, res.error)
                await asyncio.sleep(backoff)

        # Final fallback: the browser kept failing (e.g. timeouts) -> try plain HTTP once.
        if last.method == "playwright":
            alt = await self._fetch_http(url)
            if alt.ok:
                return alt
        return last

    async def _fetch_browser(self, url: str) -> FetchResult:
        page = await self._context.new_page()
        try:
            resp = await page.goto(url, wait_until="domcontentloaded", timeout=self.s.page_timeout_ms)
            status = resp.status if resp else None
            try:  # let client-side rendering settle, but don't wait forever on chatty pages
                await page.wait_for_load_state("networkidle", timeout=6_000)
            except Exception:
                pass
            # Scroll to trigger lazy-loaded sections (team grids are often lazy).
            await page.evaluate(
                """async () => { for (let i = 0; i < 4; i++) {
                     window.scrollBy(0, document.body.scrollHeight / 4);
                     await new Promise(r => setTimeout(r, 250)); } }"""
            )
            html = await page.content()
            if looks_blocked(status, html):
                await page.wait_for_timeout(5_000)  # JS challenges often self-resolve
                html = await page.content()
                if looks_blocked(None, html) or status in (403, 429):
                    return FetchResult(url, page.url, status, html, "playwright", blocked=True)
            err = f"HTTP {status}" if status and status >= 400 else None
            return FetchResult(url, page.url, status, html, "playwright", error=err)
        except Exception as e:
            return FetchResult(url, status=None, method="playwright", error=_short(e))
        finally:
            await page.close()

    async def _fetch_http(self, url: str) -> FetchResult:
        try:
            r = await self._http.get(url)
            if r.status_code == 429:
                wait = min(float(r.headers.get("retry-after", "3") or 3), 10)
                await asyncio.sleep(wait)
                r = await self._http.get(url)
            html = r.text if "html" in r.headers.get("content-type", "html") else ""
            blocked = looks_blocked(r.status_code, html)
            err = f"HTTP {r.status_code}" if r.status_code >= 400 else None
            return FetchResult(url, str(r.url), r.status_code, html, "httpx", error=err, blocked=blocked)
        except Exception as e:
            return FetchResult(url, method="httpx", error=_short(e))
