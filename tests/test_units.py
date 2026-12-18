import pytest
from pydantic import ValidationError

from lead_agent import discovery as disc
from lead_agent.agent import clean_domain, email_type
from lead_agent.browser import looks_blocked
from lead_agent.cost import estimate_cost
from lead_agent.models import CompanyExtraction, TeamMember, normalize_linkedin
from lead_agent.preprocess import build_context, clean_page

HTML = """<html><head><title>Foo | Bar</title><style>.a{}</style>
<script type="application/ld+json">{"@type":"Organization","name":"Foo Inc","email":"hi@foo.com",
"founder":{"@type":"Person","name":"Ann Lee"}}</script></head>
<body><header><nav><a href="/about">About</a><a href="/pricing">Pricing</a></nav></header>
<div class="cookie-banner">We use cookies</div>
<main><h1>Foo builds databases</h1><p>For developers.</p><p>For developers.</p>
<div><b>Ann Lee</b> CEO <a href="https://in.linkedin.com/in/annlee/?x=1">in</a></div>
<img src="logo.png" alt="logo"><svg><path d="M0"/></svg></main>
<footer><a href="mailto:sales@foo.com">Sales</a> press@foo.com logo@2x.png noreply@example.com</footer>
<script>window.x = 1</script></body></html>"""


def test_clean_page_strips_noise_and_keeps_signals():
    p = clean_page(HTML, "https://foo.com/", 5000)
    assert "# Foo builds databases" in p.markdown
    assert p.markdown.count("For developers.") == 1  # duplicate line removed
    for junk in ("cookies", "window.x", ".a{}", "Pricing", "svg", "logo.png"):
        assert junk not in p.markdown
    assert p.emails == ["sales@foo.com", "press@foo.com"]  # assets / placeholder domains rejected
    assert p.linkedin[0][0] == "https://www.linkedin.com/in/annlee"
    assert "Ann Lee" in p.linkedin[0][1]
    assert p.jsonld[0]["name"] == "Foo Inc"
    assert len(p.markdown) < len(HTML) / 4


def test_build_context_respects_budget_and_dedupes():
    a = clean_page(HTML, "https://foo.com/", 5000)
    b = clean_page(HTML.replace("Foo builds databases", "About Foo"), "https://foo.com/about", 5000)
    ctx = build_context([a, b], 3000)
    assert len(ctx) <= 3000
    assert "PRE-EXTRACTED SIGNALS" in ctx and "sales@foo.com" in ctx
    assert ctx.count("For developers.") == 1


def test_discovery_ranks_and_filters():
    html = """<a href="/about">About</a><a href="/company/team/">Our team</a><a href="/login">Login</a>
    <a href="https://docs.foo.com/x">Docs</a><a href="https://other.com/about">x</a><a href="/blog/2024/a">b</a>
    <a href="/pricing#top">Pricing</a><a href="mailto:a@b.com">m</a><a href="/contact-us">Contact</a>"""
    c = disc.extract_candidates(html, "https://www.foo.com/", "foo.com")
    urls = [x.url for x in c]
    assert urls[0] == "https://www.foo.com/company/team"
    assert "https://www.foo.com/pricing" in urls
    assert not any("login" in u or "docs." in u or "other.com" in u or "blog" in u for u in urls)
    picked = disc.pick_pages(c, 3, set())
    assert {p.category for p in picked} == {"team", "about", "contact"}


def test_conventional_guesses_only_for_missing_categories():
    got = disc.conventional_candidates("https://foo.com/", {"about", "pricing"})
    assert {c.category for c in got} == {"team", "contact"}


def test_overview_validator_forces_two_sentences():
    base = dict(company_name="X", target_audience="devs", confidence_score=0.5)
    with pytest.raises(ValidationError, match="at most 2 sentences"):
        CompanyExtraction(company_overview="One. Two. Three.", **base)
    ok = CompanyExtraction(company_overview="One thing.  Two things.", contact_emails=["MAILTO:Sales@X.io", "bad"],
                           **base)
    assert ok.contact_emails == ["sales@x.io"]


def test_linkedin_normalization():
    assert normalize_linkedin("linkedin.com/in/abc/") == "https://www.linkedin.com/in/abc"
    assert normalize_linkedin("https://www.linkedin.com/company/foo") is None  # company page, not a person
    assert TeamMember(name="A", linkedin_url="not a url").linkedin_url is None


def test_bot_wall_detection():
    assert looks_blocked(403, "")
    assert looks_blocked(200, "<title>Just a moment...</title><div id=cf-challenge>")
    assert not looks_blocked(200, "<p>captcha</p>" + "x" * 40_000)  # big real page mentioning captcha


def test_misc_helpers():
    assert clean_domain("https://www.Postman.com/about") == "postman.com"
    assert email_type("sales@x.com") == "sales"
    assert email_type("privacy@x.com") == "other"  # 'pr' prefix must not match press
    assert email_type("hiring@x.com") == "other"
    assert estimate_cost("gpt-4o-mini", 1_000_000, 0) == 0.15
    assert estimate_cost("some-local-model", 5000, 5000) == 0.0


def test_pagination_kept_tracking_dropped():
    assert disc.normalize_url("/team?page=2&utm_source=x#a", "https://foo.com/") == "https://foo.com/team?page=2"
    assert disc.normalize_url("/about?utm_source=x", "https://foo.com/") == "https://foo.com/about"


def test_linkedin_search_rejects_wrong_person():
    import asyncio

    import httpx

    from lead_agent.config import Settings
    from lead_agent.search import LinkedInSearch

    def handler(req):
        return httpx.Response(200, json={"results": [
            {"url": "https://www.linkedin.com/in/someone-else", "title": "Bob Smith - Engineer"},
            {"url": "https://in.linkedin.com/in/paulcopplestone", "title": "Paul Copplestone - CEO - Supabase"},
        ]})

    s = Settings(tavily_api_key="t", _env_file=None)
    srch = LinkedInSearch(s, httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    assert asyncio.run(srch.find_profile("Paul Copplestone", "Supabase")) == \
        "https://www.linkedin.com/in/paulcopplestone"
