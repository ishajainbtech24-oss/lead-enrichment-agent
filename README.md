# Autonomous Lead Enrichment Agent

Give it a list of company domains. For each one it renders the website in a headless browser, finds the pages
that matter (about, team, contact, pricing), cleans them into compact markdown, and asks an LLM for a strict,
validated JSON record: overview, ICP, public contact emails, leadership with LinkedIn URLs, and a confidence
score. If fields are still missing, the agent decides which pages to open next. Before anything is written to
the output, every LLM claim is checked against the scraped text.

The sample run on the three assignment domains is in [`output/output.json`](output/output.json).

## Contents

- [Quick start](#quick-start)
- [How it works](#how-it-works)
- [Output format](#output-format)
- [Resilience](#resilience)
- [Configuration](#configuration)
- [Project layout](#project-layout)
- [Tests](#tests)
- [Design decisions and trade-offs](#design-decisions-and-trade-offs)

## Quick start

Requires Python 3.10+.

```bash
git clone <this-repo> && cd lead-enrichment-agent
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m playwright install chromium                   # downloads the headless browser

cp .env.example .env                                    # then add one API key (see below)
python main.py                                          # runs postman.com, supabase.com, vapi.ai
```

Results go to `output/output.json`. Other ways to run it:

```bash
python main.py stripe.com linear.app --csv output/output.csv   # any domains, plus a flat CSV
python main.py --file domains.txt                                # one domain per line
python main.py --dry-run                                         # crawl + clean only, no API key needed
python main.py -v --max-pages 8                                  # verbose logs, bigger crawl
```

### Environment variables (`.env`)

Only one LLM key is required. Everything else is optional.

| Variable | Purpose |
|---|---|
| `LLM_PROVIDER` | `openai` (default), `groq`, `together`, `openrouter` or `ollama` |
| `OPENAI_API_KEY` / `GROQ_API_KEY` / `TOGETHER_API_KEY` / `OPENROUTER_API_KEY` | Key for the chosen provider (or set `LLM_API_KEY`) |
| `LLM_MODEL` | Override the default model (`gpt-4o-mini`, `openai/gpt-oss-120b`, ...) |
| `TAVILY_API_KEY` or `SERPAPI_API_KEY` | Enables external LinkedIn lookup for leaders the site doesn't link |

**No paid key?** Groq's free tier works: set `LLM_PROVIDER=groq`, `GROQ_API_KEY=...` and `LLM_MODE=json`
(the default Groq model is `openai/gpt-oss-120b`). The free tier has tight per-minute token limits, so also set
`DOMAIN_CONCURRENCY=1` and `MAX_CONTEXT_CHARS=12000`.
For fully local runs: `ollama pull llama3.1`, then `LLM_PROVIDER=ollama`.

## How it works

```mermaid
flowchart LR
    A[Domains] --> B[Fetch homepage<br/>Playwright]
    B --> C[Discover subpages<br/>links + sitemap + common paths]
    C --> D[Fetch top pages<br/>per category]
    D --> E[Clean to markdown<br/>+ harvest emails, LinkedIn, JSON-LD]
    E --> F[LLM extraction<br/>Pydantic via Instructor]
    F --> G{Fields missing?}
    G -- yes --> H[LLM picks next links<br/>from unvisited candidates]
    H --> D
    G -- no --> I[Grounding check<br/>drop invented data]
    I --> J[LinkedIn search<br/>optional]
    J --> K[Confidence score] --> L[output.json / .csv]
```

**1. Browsing and content retrieval** (`browser.py`, `discovery.py`)
- Playwright renders each page (`domcontentloaded`, then up to 6 s for `networkidle`, then a short auto-scroll
  so lazy-loaded team grids appear). Images, fonts and media are blocked at the network layer, which makes
  pages load faster.
- Subpages come from three sources: links in the rendered homepage, `sitemap.xml`, and conventional paths
  (`/about`, `/team`, `/contact`, `/pricing`), which are guessed only for categories that weren't found.
- Every link gets a category and a score from its URL and anchor text. Login, legal, docs, blog articles,
  assets and off-site links are filtered out. The crawler takes the best page in each category first, so
  six pages cover about + team + contact + pricing rather than six blog posts. Pagination params (`?page=2`)
  are kept; tracking params are dropped.

**2. Pre-processing and token optimisation** (`preprocess.py`)
- High-value signals are harvested from the full DOM **before** stripping, because they live in exactly the
  parts that get stripped: `mailto:` links and emails in footers, LinkedIn links on team cards (stored with
  the card text, so a URL can be matched to a name), and JSON-LD `Organization`/`Person` data.
- After that, `script`, `style`, `svg`, `iframe`, `nav`, site `header`, `footer`, forms, cookie banners and
  modals are removed. `<main>` is used when present. The rest becomes markdown with links flattened to text
  and images dropped.
- Duplicate lines are removed within a page and across pages (shared boilerplate). Each page and the whole
  context have character budgets (default 6k per page, 24k total, about 6k tokens).
- `usage.raw_html_chars` and `usage.llm_context_chars` in the output show the reduction for each domain. On
  the test fixtures, raw HTML is about 50x larger than what reaches the LLM.

**3. LLM extraction with structured outputs** (`llm.py`, `models.py`)
- [Instructor](https://python.useinstructor.com/) on top of the OpenAI SDK. The `CompanyExtraction` Pydantic
  model is sent as a JSON-schema tool, and the response is parsed and validated.
- Validators enforce the contract. For example, an overview longer than two sentences raises an error, and
  Instructor re-asks the model with that error message (up to `LLM_MAX_RETRIES`). Emails are normalised, and
  LinkedIn URLs that aren't personal profiles become `null`.
- The system prompt forbids outside knowledge and guessing, and includes a rubric for the self-assessed
  confidence. Temperature is 0.
- One client covers OpenAI, Groq, Together, OpenRouter and Ollama, because they all speak the OpenAI protocol.
  Ollama uses JSON mode instead of tool calling.

**4. Agentic navigation (bonus)** (`agent.py`)
- After the first extraction, if leadership or contact emails are missing, the LLM gets the list of missing
  fields plus up to 25 unvisited candidate links (from the homepage, the sitemap and every crawled subpage).
  It returns a `NavigationDecision`: whether to continue, which URLs (max 3), and why.
- Only URLs from the candidate list are accepted, so the model can't send the crawler off-site. The loop
  runs at most `MAX_AGENT_STEPS` times (default 2) and stops early when nothing new was fetched. Each step is
  logged in `agent_trace`.

**5. Grounding (anti-hallucination)**
- Emails are kept only if they appear in the scraped HTML or text. Generic company-domain inboxes that the
  regex found but the LLM skipped are added back.
- Leaders are kept only if their name appears in the scraped content.
- A LinkedIn URL is kept only if it was on the page. If the LLM missed one, a deterministic join attaches the
  LinkedIn link whose team-card text contains the person's name.
- Everything that gets dropped is listed in `warnings`, so the filtering is visible.

**6. External LinkedIn lookup (bonus)** (`search.py`)
- For leaders the site doesn't link, the agent queries Tavily or SerpAPI with
  `"<name>" <company> site:linkedin.com/in`. A result is accepted only if it is a profile URL whose title
  contains the person's surname, and results that also mention the company are preferred. Source is recorded
  as `linkedin_source: "search"`.

**7. Confidence score**

`data_confidence_score` is not only the model's opinion. It is a weighted sum of facts the pipeline can
verify, plus the LLM's self-assessment at 15% weight:

| Component | Weight | Rule |
|---|---|---|
| overview | 0.20 | present |
| target_audience | 0.15 | present |
| contact_points | 0.15 | at least one grounded email |
| leadership | 0.25 | 0.15 if any leader + 0.10 x share with LinkedIn |
| source_coverage | 0.10 | pages fetched (3+ = full), reduced if no about/team page |
| llm_self_assessment | 0.15 | the model's `confidence_score` x 0.15 |

The breakdown is in `confidence_breakdown`, so the score can be explained. `status` is `success` (score of
0.6 or more), `partial` or `failed`.

**8. Cost tracking (bonus)** (`cost.py`)

Token counts come from the API's `usage` field, accumulated across extraction, re-asks and navigation calls.
They are converted to USD with a per-model price table. Prices change, so override them with
`PRICE_INPUT_PER_M` / `PRICE_OUTPUT_PER_M`. Per-domain usage is under `usage`, and batch totals are under
`summary`.

## Output format

`output/output.json`:

```jsonc
// shape only; values are illustrative
{
  "summary": { "domains": 3, "succeeded": 3, "partial": 0, "failed": 0,
               "total_tokens": 21450, "total_estimated_cost_usd": 0.0041 },
  "results": [
    {
      "domain": "example.com",
      "status": "success",
      "company_name": "...",
      "company_overview": "Two sentences.",
      "target_audience": "...",
      "icp_segments": ["..."],
      "contact_points": [{ "email": "support@example.com", "type": "support", "source": "page_content" }],
      "key_leadership": [{ "name": "...", "title": "...", "linkedin_url": "https://www.linkedin.com/in/...",
                           "linkedin_source": "website" }],
      "data_confidence_score": 0.82,
      "confidence_breakdown": { "overview": 0.2, "...": 0.0 },
      "pages_crawled": [{ "url": "...", "status": 200, "fetch_method": "playwright", "clean_chars": 4210,
                          "error": null, "discovered_by": "heuristic" }],
      "agent_trace": ["homepage fetched via playwright ...", "agent step 1: ..."],
      "errors": [],
      "warnings": ["dropped ungrounded email from LLM: ..."],
      "usage": { "llm_calls": 3, "prompt_tokens": 7012, "completion_tokens": 410, "total_tokens": 7422,
                 "estimated_cost_usd": 0.0013, "raw_html_chars": 812345, "llm_context_chars": 18950 },
      "model": "gpt-4o-mini",
      "duration_seconds": 21.4,
      "extracted_at": "2026-12-19T10:00:00+00:00"
    }
  ]
}
```

`--csv` writes one flat row per company (emails and leaders joined with `;`).

## Resilience

The rule: **a domain can fail, the batch can't.** `fetch()` never raises, and each domain runs inside its own
`try/except` with a structured error.

| Problem | Handling |
|---|---|
| 404 / other 4xx | Recorded on that page, not retried, crawl continues |
| Timeout / network error | Retried with backoff, then a plain-HTTP attempt, then recorded |
| Bot wall (403/429/503, Cloudflare "Just a moment", captcha pages) | Detected, waits 5 s for JS challenges to clear, tries plain HTTP, then marks the page `blocked`. It never tries to solve captchas. |
| HTTP 429 | Honours `Retry-After` (max 10 s) |
| LLM rate limits / 5xx | OpenAI SDK retries with exponential backoff; a semaphore caps parallel LLM calls |
| LLM returns invalid JSON / breaks schema | Instructor re-asks with the validation error |
| LLM fails entirely | Degraded record from deterministic data (title, meta description, regex emails), status `partial` |
| Page renders no text | Flagged `page rendered almost no text` |
| Browser can't start | Whole run falls back to HTTP-only fetching |
| robots.txt disallows a page | Skipped and recorded (`RESPECT_ROBOTS_TXT=false` to disable) |
| Apex domain fails | Retries `www.` |
| Bad input (empty string, garbage) | `failed` record, no crash |

## Configuration

All settings are environment variables (see `.env.example`), loaded by `pydantic-settings` in `config.py`.
The most useful ones: `MAX_PAGES_PER_DOMAIN` (6), `MAX_AGENT_STEPS` (2), `PAGE_TIMEOUT_MS` (25000),
`DOMAIN_CONCURRENCY` (3), `MAX_CONTEXT_CHARS` (24000), `HEADLESS` (true), `BROWSER_CHANNEL`
(`chrome` to use an installed Chrome).

## Project layout

```
lead_agent/
  config.py      settings + provider defaults
  models.py      Pydantic schemas: LLM-facing (CompanyExtraction, NavigationDecision) and output (LeadRecord)
  browser.py     Playwright fetcher, bot-wall detection, retries, HTTP fallback, robots.txt
  discovery.py   link extraction, categorisation, scoring, sitemap, page selection
  preprocess.py  HTML -> markdown, signal harvesting, context budgeting
  llm.py         Instructor client + prompts
  agent.py       orchestration, agent loop, grounding, scoring
  search.py      Tavily / SerpAPI LinkedIn lookup
  cost.py        token pricing
  output.py      JSON / CSV writers
  cli.py         argument parsing, summary table
main.py          entry point
tests/           unit, LLM-client and end-to-end tests
```

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

The 16 tests run fully offline:
- **Unit tests**: HTML cleaning (scripts, CSS, SVGs, nav and cookie banners removed; emails and LinkedIn
  harvested; asset/placeholder emails rejected), link scoring and filtering, schema validators, bot-wall
  detection, pagination handling, and the wrong-person filter in LinkedIn search.
- **LLM client test**: real OpenAI SDK + Instructor against a mocked HTTP API. It serves a 429, then an
  invalid answer, then a valid one, and checks retry, re-ask and token accounting.
- **End-to-end test**: real headless Chromium against local fixture sites, with a fake LLM. One site renders
  its content with JavaScript, has a 404 `/team`, a Cloudflare-style 403 `/contact` and a leadership page
  that is only reachable via the agent loop. A second site has subpages that time out, and a third domain is
  unreachable. The test checks that JS content reached the model, no raw HTML did, the agent found the
  leadership page, invented emails and people were dropped, LinkedIn URLs were joined from the page, and the
  batch finished.

CI runs the same suite on every push (`.github/workflows/tests.yml`).

## Design decisions and trade-offs

- **Custom tool-calling loop instead of LangGraph or Browser-Use.** The task has two decisions (extract,
  then "which page next?"). A small, explicit loop is easier to debug, cheaper (two to three LLM calls per
  domain), and its behaviour is visible in `agent_trace`. The heavy, deterministic work (rendering, cleaning,
  link scoring) stays in plain code.
- **Heuristics first, LLM second.** The LLM only chooses among pre-scored, same-site candidates. This keeps
  costs predictable and prevents off-site wandering.
- **Grounding over trust.** The output contains only what the site or a verified search result actually
  says. A missing field is better for lead data than a plausible invented one.
- **Polite crawling.** Respects robots.txt, uses at most 3 parallel requests per host and a small page
  budget, and doesn't try to defeat bot protection.

**Possible next steps:** a persistent cache so reruns don't refetch, a `/team` card parser for very large
team grids, per-field source URLs (citations), and a small eval set with hand-labelled ground truth to tune
prompts and weights.
