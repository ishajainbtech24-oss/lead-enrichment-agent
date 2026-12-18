"""End-to-end run against local fixture sites with a real headless browser.

The LLM is replaced by FakeLLM (see conftest.py); everything else is the real
pipeline: Playwright rendering, discovery, cleaning, agent loop, grounding,
scoring and error handling.
"""

import asyncio
import json
import os

import pytest

from fixture_server import FixtureSites
from lead_agent.agent import EnrichmentAgent
from lead_agent.browser import Fetcher
from lead_agent.config import Settings
from lead_agent.output import write_csv, write_json


def settings(**kw) -> Settings:
    base = dict(url_scheme="http", page_timeout_ms=3000, max_pages_per_domain=5, max_agent_steps=2,
                browser_channel=os.getenv("TEST_BROWSER_CHANNEL") or None, enable_search=False, _env_file=None)
    base.update(kw)
    return Settings(**base)


async def run(domains, fake_llm, **kw):
    s = settings(**kw)
    async with Fetcher(s) as f:
        agent = EnrichmentAgent(s, f, fake_llm)
        return await agent.run(domains), f.browser_available


def test_full_pipeline(fake_llm, tmp_path):
    with FixtureSites() as sites:
        acme, slow = sites.host("acme"), sites.host("slow")
        dead = "127.0.0.1:1"  # nothing listens here
        records, browser_ok = asyncio.run(run([acme, slow, dead], fake_llm))

    assert browser_ok, "headless Chrome should be available in the test environment"
    by = {r.domain: r for r in records}
    a, s, d = by[acme], by[slow], by[dead]

    # --- Acme: JS content rendered, agent found the leadership page --------
    assert a.status == "success"
    first_ctx = fake_llm.contexts[0]
    assert "rocket APIs for developers" in first_ctx  # only exists after JS runs
    assert "var big" not in first_ctx and ".x{color:red}" not in first_ctx and "<" not in first_ctx
    assert any(p.url.endswith("/leadership") and p.discovered_by == "agent" for p in a.pages_crawled)
    assert any("agent step 1" in t for t in a.agent_trace)

    names = {ld.name: ld for ld in a.key_leadership}
    assert set(names) == {"Jane Rivera", "Omar Haddad", "Li Wei"}  # Ghost Person dropped
    assert names["Jane Rivera"].linkedin_url == "https://www.linkedin.com/in/jane-rivera-acme"
    assert names["Omar Haddad"].linkedin_url == "https://www.linkedin.com/in/omarhaddad"  # joined from page
    assert names["Li Wei"].linkedin_url is None
    assert [c.email for c in a.contact_points] == ["hello@acme.dev"]  # invented@ dropped
    assert any("ungrounded email" in w for w in a.warnings) and any("Ghost Person" in w for w in a.warnings)

    statuses = {p.url.rsplit("/", 1)[-1]: p for p in a.pages_crawled}
    assert statuses["contact"].error and "blocked" in statuses["contact"].error
    assert statuses["team"].status == 404
    assert 0.6 <= a.data_confidence_score <= 1.0
    assert a.usage.raw_html_chars > 5 * a.usage.llm_context_chars  # token savings
    assert a.usage.llm_calls >= 3 and a.usage.total_tokens > 0

    # --- Slow site: subpage timeouts don't stop it ------------------------------
    assert s.status in ("success", "partial")
    assert any(p.error and "Timeout" in p.error for p in s.pages_crawled if p.url.endswith("/about"))

    # --- Dead site: failed cleanly -------------------------------------------
    assert d.status == "failed" and d.errors and d.errors[0].startswith("homepage could not be fetched")

    write_json(records, tmp_path / "o.json")
    write_csv(records, tmp_path / "o.csv")
    data = json.loads((tmp_path / "o.json").read_text())
    assert data["summary"]["domains"] == 3 and data["summary"]["failed"] == 1


def test_dry_run_and_http_fallback(fake_llm):
    """Browser forced unavailable -> HTTP-only mode still produces a record; dry run skips the LLM."""
    with FixtureSites() as sites:
        acme = sites.host("acme")
        s = settings(browser_channel="no-such-browser")

        async def go():
            async with Fetcher(s) as f:
                assert not f.browser_available
                return await EnrichmentAgent(s, f, None, dry_run=True).enrich(acme)

        rec = asyncio.run(go())
    assert rec.status == "partial"
    assert rec.company_name == "Acme"
    assert rec.usage.llm_calls == 0
    assert all(p.fetch_method in ("httpx", "none") for p in rec.pages_crawled)


@pytest.mark.parametrize("bad", ["", "   ", "not a domain at all"])
def test_garbage_input_never_raises(fake_llm, bad):
    s = settings(page_timeout_ms=1500)

    async def go():
        async with Fetcher(s) as f:
            return await EnrichmentAgent(s, f, fake_llm).enrich(bad)

    rec = asyncio.run(go())
    assert rec.status == "failed"
