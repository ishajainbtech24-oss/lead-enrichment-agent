"""HTML -> compact, LLM-ready markdown.

Raw HTML is never sent to the model. For each page we:
  1. Harvest high-value signals from the *full* DOM first (mailto links,
     emails in text, LinkedIn profile links with the name next to them,
     JSON-LD Organization/Person data), because footers and team cards
     are exactly where these live and they are stripped in step 2.
  2. Remove scripts, styles, SVGs, iframes, nav, header, footer, cookie
     banners and modals; prefer <main> when the page has one.
  3. Convert what is left to markdown with links flattened to text and
     images dropped, collapse whitespace, drop duplicate lines.
``build_context`` then merges pages under a character budget, removing
lines repeated across pages (shared boilerplate).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from bs4 import BeautifulSoup, Comment
from markdownify import markdownify

from .models import EMAIL_RE, normalize_linkedin

EMAIL_IN_TEXT = re.compile(r"(?<![\w.+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}(?![\w-])")
STRIP_TAGS = ["script", "style", "noscript", "svg", "iframe", "canvas", "template", "picture", "video", "audio",
              "nav", "footer", "aside", "form", "button", "select", "input", "dialog"]
NOISE_ATTR = re.compile(r"(cookie|consent|gdpr|modal|popup|newsletter|banner-ad|announcement-bar|skip-link)", re.I)
FAKE_EMAIL_DOMAINS = ("example.com", "domain.com", "email.com", "sentry.io", "wixpress.com", "yourcompany.com")
ASSET_SUFFIX = re.compile(r"\.(png|jpe?g|gif|svg|webp|css|js)$", re.I)


@dataclass
class CleanPage:
    url: str
    title: str = ""
    description: str = ""
    markdown: str = ""
    emails: list[str] = field(default_factory=list)
    linkedin: list[tuple[str, str]] = field(default_factory=list)  # (url, nearby text)
    jsonld: list[dict] = field(default_factory=list)
    raw_chars: int = 0


def _valid_email(e: str) -> bool:
    e = e.lower()
    return bool(EMAIL_RE.match(e)) and not ASSET_SUFFIX.search(e) and not e.endswith(FAKE_EMAIL_DOMAINS)


def extract_emails(soup: BeautifulSoup) -> list[str]:
    found: list[str] = []
    for a in soup.select('a[href^="mailto:"]'):
        addr = a["href"][7:].split("?")[0].strip().lower()
        if _valid_email(addr) and addr not in found:
            found.append(addr)
    for m in EMAIL_IN_TEXT.findall(soup.get_text(" ")):
        m = m.lower().strip(".")
        if _valid_email(m) and m not in found:
            found.append(m)
    return found


def extract_linkedin(soup: BeautifulSoup) -> list[tuple[str, str]]:
    """LinkedIn *profile* links plus the closest readable text (usually name + title)."""
    out: dict[str, str] = {}
    for a in soup.select('a[href*="linkedin.com/in/"], a[href*="linkedin.com/pub/"]'):
        url = normalize_linkedin(a["href"])
        if not url or url in out:
            continue
        ctx, node = "", a
        for _ in range(4):  # climb until the container has some text (a team card)
            node = node.parent
            if node is None:
                break
            ctx = " ".join(node.get_text(" ", strip=True).split())
            if len(ctx) >= 6:
                break
        out[url] = ctx[:160]
    return list(out.items())


def extract_jsonld(soup: BeautifulSoup) -> list[dict]:
    keep = ("@type", "name", "legalName", "description", "email", "founder", "founders", "employee",
            "foundingDate", "address", "sameAs", "contactPoint", "jobTitle")
    items: list[dict] = []
    for tag in soup.find_all("script", type="application/ld+json"):
        try:
            data = json.loads(tag.string or "")
        except Exception:
            continue
        for obj in data if isinstance(data, list) else data.get("@graph", [data]):
            if isinstance(obj, dict) and str(obj.get("@type", "")) in ("Organization", "Corporation", "Person",
                                                                        "SoftwareApplication", "WebSite"):
                items.append({k: obj[k] for k in keep if k in obj})
    return items


def html_to_markdown(soup: BeautifulSoup) -> str:
    for c in soup.find_all(string=lambda t: isinstance(t, Comment)):
        c.extract()
    for t in soup(STRIP_TAGS):
        t.decompose()
    for t in soup.find_all("header"):
        if t.find_parent("main") is None:  # site header = nav; a <header> inside <main> is often the hero
            t.decompose()
    for t in soup.find_all(attrs={"aria-hidden": "true"}):
        t.decompose()
    for t in soup.find_all(attrs={"role": ["navigation", "banner", "contentinfo", "dialog"]}):
        t.decompose()
    for t in soup.find_all(True):
        if t.attrs is None:  # already removed with its parent
            continue
        marker = " ".join(t.get("class", [])) + " " + (t.get("id") or "")
        if NOISE_ATTR.search(marker):
            t.decompose()

    root = soup.find("main") or soup.body or soup
    md = markdownify(str(root), heading_style="ATX", strip=["a", "img"], bullets="-")
    lines, seen = [], set()
    for line in md.splitlines():
        line = re.sub(r"\s+", " ", line).strip()
        if not line or line in ("-", "*", "#", "|"):
            continue
        key = line.lower()
        if key in seen and len(line) < 200:
            continue  # repeated cards/logos/CTAs
        seen.add(key)
        lines.append(line)
    return "\n".join(lines)


def clean_page(html: str, url: str, max_chars: int) -> CleanPage:
    soup = BeautifulSoup(html, "lxml")
    page = CleanPage(url=url, raw_chars=len(html))
    page.title = (soup.title.get_text(strip=True) if soup.title else "")[:150]
    meta = soup.find("meta", attrs={"name": "description"}) or soup.find("meta", attrs={"property": "og:description"})
    page.description = (meta.get("content", "") if meta else "")[:300]
    page.emails = extract_emails(soup)
    page.linkedin = extract_linkedin(soup)
    page.jsonld = extract_jsonld(soup)
    md = html_to_markdown(soup)
    if len(md) > max_chars:
        md = md[:max_chars].rsplit("\n", 1)[0] + "\n[...truncated]"
    page.markdown = md
    return page


def build_context(pages: list[CleanPage], budget: int) -> str:
    """Merge cleaned pages into one prompt context under ``budget`` characters."""
    signals: list[str] = []
    emails = sorted({e for p in pages for e in p.emails})
    if emails:
        signals.append("Emails found in page HTML: " + ", ".join(emails))
    li = {u: ctx for p in pages for u, ctx in p.linkedin}
    if li:
        signals.append("LinkedIn profile links found (url -> nearby text):\n" +
                       "\n".join(f"- {u} -> {c}" for u, c in li.items()))
    jl = [j for p in pages for j in p.jsonld]
    if jl:
        signals.append("Structured data (JSON-LD): " + json.dumps(jl, ensure_ascii=False)[:1500])
    header = "### PRE-EXTRACTED SIGNALS\n" + ("\n".join(signals) if signals else "(none)") + "\n"

    remaining = max(budget - len(header), 2000)
    per_page = max(remaining // max(len(pages), 1), 800)
    seen: set[str] = set()
    blocks: list[str] = []
    for p in pages:
        kept = []
        for line in p.markdown.splitlines():
            k = line.lower()
            if k in seen and len(line) < 200:
                continue  # boilerplate shared across pages
            seen.add(k)
            kept.append(line)
        body = "\n".join(kept)[:per_page]
        meta = f"Title: {p.title}\n" + (f"Meta description: {p.description}\n" if p.description else "")
        blocks.append(f"### SOURCE: {p.url}\n{meta}{body}")
    return (header + "\n" + "\n\n".join(blocks))[:budget]
