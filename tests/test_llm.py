"""LLMClient against a mocked OpenAI-compatible HTTP API (no network, real SDK + Instructor).

Sequence served by the mock: 429 rate limit -> response that breaks the
2-sentence rule -> valid response. The client must survive the 429, re-ask
after the validation error, and return a valid object with usage counted.
"""

import asyncio
import json

import httpx

from lead_agent.config import Settings
from lead_agent.llm import EXTRACTION_SYSTEM, LLMClient
from lead_agent.models import CompanyExtraction, Usage


def completion(args: dict, n: int) -> dict:
    return {
        "id": f"c{n}", "object": "chat.completion", "created": 0, "model": "gpt-4o-mini",
        "choices": [{"index": 0, "finish_reason": "tool_calls", "message": {
            "role": "assistant", "content": None,
            "tool_calls": [{"id": f"t{n}", "type": "function",
                            "function": {"name": "CompanyExtraction", "arguments": json.dumps(args)}}]}}],
        "usage": {"prompt_tokens": 1000, "completion_tokens": 100, "total_tokens": 1100},
    }


def test_rate_limit_then_reask_then_success():
    calls = []
    good = {"company_name": "Supabase", "company_overview": "Supabase is a Postgres development platform. It "
            "bundles auth, storage and realtime APIs.", "target_audience": "Developers building backends",
            "contact_emails": ["support@supabase.com"], "key_leadership": [], "confidence_score": 0.7}
    bad = dict(good, company_overview="One. Two. Three.")

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(json.loads(request.content))
        if len(calls) == 1:
            return httpx.Response(429, headers={"retry-after": "0"}, json={"error": {"message": "slow down"}})
        return httpx.Response(200, json=completion(bad if len(calls) == 2 else good, len(calls)))

    s = Settings(llm_provider="openai", llm_api_key="test", llm_model="gpt-4o-mini", _env_file=None)
    client = LLMClient(s, http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    usage = Usage()
    out = asyncio.run(client.structured(CompanyExtraction, EXTRACTION_SYSTEM, "content", usage))

    assert isinstance(out, CompanyExtraction) and out.company_name == "Supabase"
    assert len(calls) == 3
    assert calls[1]["tools"][0]["function"]["name"] == "CompanyExtraction"  # JSON-schema tool calling
    reask = json.dumps(calls[2]["messages"])
    assert "at most 2 sentences" in reask  # validation error fed back to the model
    assert usage.llm_calls == 1 and usage.total_tokens >= 1100 and usage.estimated_cost_usd > 0
