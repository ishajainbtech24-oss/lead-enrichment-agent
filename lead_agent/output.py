"""Write results as JSON (full detail) and CSV (one flat row per company)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from .models import LeadRecord


def write_json(records: list[LeadRecord], path: Path) -> None:
    total = {
        "domains": len(records),
        "succeeded": sum(r.status == "success" for r in records),
        "partial": sum(r.status == "partial" for r in records),
        "failed": sum(r.status == "failed" for r in records),
        "total_tokens": sum(r.usage.total_tokens for r in records),
        "total_estimated_cost_usd": round(sum(r.usage.estimated_cost_usd for r in records), 6),
    }
    payload = {"summary": total, "results": [r.model_dump(mode="json") for r in records]}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def write_csv(records: list[LeadRecord], path: Path) -> None:
    cols = ["domain", "status", "company_name", "company_overview", "target_audience", "contact_emails",
            "leadership", "data_confidence_score", "pages_crawled", "total_tokens", "estimated_cost_usd",
            "errors"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in records:
            w.writerow({
                "domain": r.domain,
                "status": r.status,
                "company_name": r.company_name or "",
                "company_overview": r.company_overview or "",
                "target_audience": r.target_audience or "",
                "contact_emails": "; ".join(c.email for c in r.contact_points),
                "leadership": "; ".join(
                    f"{ld.name} ({ld.title or 'n/a'})" + (f" {ld.linkedin_url}" if ld.linkedin_url else "")
                    for ld in r.key_leadership),
                "data_confidence_score": r.data_confidence_score,
                "pages_crawled": len(r.pages_crawled),
                "total_tokens": r.usage.total_tokens,
                "estimated_cost_usd": r.usage.estimated_cost_usd,
                "errors": " | ".join(r.errors),
            })
