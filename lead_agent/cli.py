"""Command-line entry point.

    python main.py                                # the 3 assignment domains
    python main.py stripe.com linear.app          # any domains
    python main.py --file domains.txt --csv out/output.csv
    python main.py --dry-run                      # crawl + clean only, no LLM key needed
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from pathlib import Path

from rich.console import Console
from rich.logging import RichHandler
from rich.table import Table

from .agent import EnrichmentAgent
from .browser import Fetcher
from .config import get_settings
from .llm import LLMClient
from .output import write_csv, write_json
from .search import LinkedInSearch

DEFAULT_DOMAINS = ["postman.com", "supabase.com", "vapi.ai"]
console = Console()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Autonomous lead enrichment agent")
    p.add_argument("domains", nargs="*", help="Company domains (default: the 3 assignment targets)")
    p.add_argument("--file", type=Path, help="Text file with one domain per line")
    p.add_argument("--out", type=Path, default=Path("output/output.json"), help="JSON output path")
    p.add_argument("--csv", type=Path, help="Also write a flat CSV to this path")
    p.add_argument("--dry-run", action="store_true", help="Crawl and pre-process only; skip the LLM")
    p.add_argument("--no-search", action="store_true", help="Disable external LinkedIn search")
    p.add_argument("--max-pages", type=int, help="Override MAX_PAGES_PER_DOMAIN")
    p.add_argument("-v", "--verbose", action="store_true")
    return p.parse_args(argv)


def print_summary(records) -> None:
    t = Table(title="Lead enrichment results", show_lines=False)
    for col in ("Domain", "Status", "Company", "Emails", "Leaders", "Confidence", "Tokens", "Cost $", "Time s"):
        t.add_column(col)
    colors = {"success": "green", "partial": "yellow", "failed": "red"}
    for r in records:
        t.add_row(r.domain, f"[{colors[r.status]}]{r.status}[/]", r.company_name or "-",
                  str(len(r.contact_points)), str(len(r.key_leadership)), f"{r.data_confidence_score:.2f}",
                  f"{r.usage.total_tokens:,}", f"{r.usage.estimated_cost_usd:.5f}", f"{r.duration_seconds:.1f}")
    console.print(t)


async def amain(args: argparse.Namespace) -> int:
    settings = get_settings()
    if args.max_pages:
        settings.max_pages_per_domain = args.max_pages
    domains = list(args.domains)
    if args.file:
        domains += [ln.strip() for ln in args.file.read_text().splitlines() if ln.strip() and not ln.startswith("#")]
    domains = list(dict.fromkeys(domains or DEFAULT_DOMAINS))

    llm = None
    if not args.dry_run:
        try:
            llm = LLMClient(settings)
        except RuntimeError as e:
            console.print(f"[red]{e}[/]\nTip: run with --dry-run to test crawling without a key.")
            return 2

    console.print(f"Enriching {len(domains)} domain(s) with "
                  f"{'no LLM (dry run)' if llm is None else settings.llm_provider + ':' + llm.model}")
    async with Fetcher(settings) as fetcher:
        search = None if args.no_search else LinkedInSearch(settings)
        agent = EnrichmentAgent(settings, fetcher, llm, search, dry_run=args.dry_run)
        records = await agent.run(domains)

    write_json(records, args.out)
    if args.csv:
        write_csv(records, args.csv)
    print_summary(records)
    console.print(f"Saved {args.out}" + (f" and {args.csv}" if args.csv else ""))
    return 0 if any(r.status != "failed" for r in records) else 1


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(message)s",
        handlers=[RichHandler(console=console, show_path=False, markup=False)],
    )
    for noisy in ("httpx", "openai", "instructor", "asyncio"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    sys.exit(asyncio.run(amain(args)))
