"""Subpage discovery: find the few pages most likely to hold company intel.

Links come from three places: anchors on fetched pages, sitemap.xml, and a
small set of conventional paths (/about, /team ...) used only when nothing
in that category was discovered. Every candidate gets a category and a score;
``pick_pages`` then chooses a diverse set (best page per category first).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from urllib.parse import urljoin, urlparse, urlunparse

from bs4 import BeautifulSoup

CATEGORY_KEYWORDS: dict[str, tuple[str, ...]] = {
    "team": ("team", "leadership", "founders", "people", "management", "our-team", "who-we-are"),
    "about": ("about", "company", "story", "mission", "our-company"),
    "contact": ("contact", "support", "help", "get-in-touch", "talk-to-sales", "sales"),
    "pricing": ("pricing", "plans", "price"),
    "press": ("press", "newsroom", "media", "news"),
    "careers": ("careers", "jobs", "join-us", "hiring"),
}
CATEGORY_WEIGHT = {"team": 10, "about": 9, "contact": 8, "pricing": 6, "press": 4, "careers": 3}
CONVENTIONAL_PATHS = {
    "about": ["/about", "/company", "/about-us"],
    "team": ["/team", "/company/team", "/about/team"],
    "contact": ["/contact", "/contact-us"],
    "pricing": ["/pricing"],
}
SKIP_PATH = re.compile(
    r"(login|signin|sign-in|signup|sign-up|register|logout|privacy|terms|legal|cookie|gdpr|dpa|"
    r"/docs?/|/api/|/blog/.+|/changelog|/status|/cdn-cgi/|/tag/|/category/)",
    re.I,
)
SKIP_EXT = re.compile(r"\.(pdf|png|jpe?g|gif|svg|webp|zip|mp4|mp3|xml|json|css|js)$", re.I)
PAGINATION_PARAM = re.compile(r"^(page|p|pg)=\d+$", re.I)
SKIP_SUBDOMAINS = ("docs.", "blog.", "app.", "status.", "community.", "learning.", "dashboard.", "console.")


@dataclass
class Candidate:
    url: str
    category: str
    score: float
    anchor: str = ""
    source: str = "heuristic"  # heuristic | sitemap | seed


def base_domain(domain_or_url: str) -> str:
    host = urlparse(domain_or_url if "//" in domain_or_url else "//" + domain_or_url).netloc or domain_or_url
    host = host.lower().split(":")[0]
    return host[4:] if host.startswith("www.") else host


def normalize_url(href: str, base_url: str) -> str | None:
    if not href or href.startswith(("mailto:", "tel:", "javascript:", "#")):
        return None
    u = urlparse(urljoin(base_url, href))
    if u.scheme not in ("http", "https"):
        return None
    path = re.sub(r"/{2,}", "/", u.path or "/")
    if len(path) > 1:
        path = path.rstrip("/")
    # Drop tracking params and fragments, but keep pagination (?page=2) so paginated team lists work.
    query = "&".join(q for q in u.query.split("&") if PAGINATION_PARAM.match(q))
    return urlunparse((u.scheme, u.netloc.lower(), path, "", query, ""))


def is_internal(url: str, domain: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    root = base_domain(domain)
    if host in (root, "www." + root):
        return True
    return host.endswith("." + root) and not host.startswith(SKIP_SUBDOMAINS)


def categorize(url: str, anchor: str = "") -> tuple[str, float]:
    path = urlparse(url).path.lower()
    text = f"{path} {anchor.lower()}"
    best, score = "other", 0.0
    for cat, words in CATEGORY_KEYWORDS.items():
        if any(w in text for w in words):
            s = CATEGORY_WEIGHT[cat]
            if any(w in path for w in words):
                s += 2  # keyword in the URL itself is a stronger signal than anchor text
            if s > score:
                best, score = cat, s
    depth = path.count("/")
    score -= max(0, depth - 2) * 1.5  # deep pages are usually articles, not company pages
    return best, score


def extract_candidates(html: str, page_url: str, domain: str) -> list[Candidate]:
    soup = BeautifulSoup(html, "lxml")
    seen: dict[str, Candidate] = {}
    for a in soup.find_all("a", href=True):
        url = normalize_url(a["href"], page_url)
        if not url or not is_internal(url, domain):
            continue
        path = urlparse(url).path
        if path in ("", "/") or SKIP_PATH.search(path + "/") or SKIP_EXT.search(path):
            continue
        anchor = " ".join(a.get_text(" ", strip=True).split())[:80]
        cat, score = categorize(url, anchor)
        if cat == "other":
            continue
        if url not in seen or seen[url].score < score:
            seen[url] = Candidate(url, cat, score, anchor)
    return sorted(seen.values(), key=lambda c: -c.score)


def parse_sitemap(xml: str, domain: str, limit: int = 400) -> list[Candidate]:
    out: list[Candidate] = []
    for loc in re.findall(r"<loc>\s*([^<\s]+)\s*</loc>", xml)[:limit]:
        url = normalize_url(loc, f"https://{domain}")
        if not url or not is_internal(url, domain) or SKIP_EXT.search(url):
            continue
        path = urlparse(url).path
        if SKIP_PATH.search(path + "/"):
            continue
        cat, score = categorize(url)
        if cat != "other":
            out.append(Candidate(url, cat, score - 0.5, source="sitemap"))
    return out


def conventional_candidates(home_url: str, have: set[str]) -> list[Candidate]:
    """Guess standard paths only for categories that had no discovered link."""
    out = []
    for cat, paths in CONVENTIONAL_PATHS.items():
        if cat in have:
            continue
        out.append(Candidate(urljoin(home_url, paths[0]), cat, CATEGORY_WEIGHT[cat] - 3, source="seed"))
    return out


def merge(*groups: list[Candidate]) -> list[Candidate]:
    best: dict[str, Candidate] = {}
    for g in groups:
        for c in g:
            if c.url not in best or best[c.url].score < c.score:
                best[c.url] = c
    return sorted(best.values(), key=lambda c: -c.score)


def pick_pages(candidates: list[Candidate], limit: int, exclude: set[str]) -> list[Candidate]:
    """Best candidate per category first (diversity), then fill by score."""
    pool = [c for c in candidates if c.url not in exclude]
    chosen: list[Candidate] = []
    for cat in sorted(CATEGORY_WEIGHT, key=lambda k: -CATEGORY_WEIGHT[k]):
        if cat in ("careers", "press"):
            continue
        top = next((c for c in pool if c.category == cat), None)
        if top:
            chosen.append(top)
    for c in pool:
        if len(chosen) >= limit:
            break
        if c not in chosen and c.category not in ("careers",):
            chosen.append(c)
    return chosen[:limit]
