import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from lead_agent.models import CompanyExtraction, NavigationDecision, TeamMember, Usage  # noqa: E402


class FakeLLM:
    """Deterministic stand-in for the LLM. It reads the context it is given, so the
    test proves the pipeline really delivered page text to the model. It also
    returns one invented email and one invented person to exercise grounding."""

    model = "fake-model"

    def __init__(self):
        self.contexts: list[str] = []
        self.nav_prompts: list[str] = []

    async def structured(self, response_model, system, user, usage: Usage):
        usage.llm_calls += 1
        usage.prompt_tokens += len(user) // 4
        usage.completion_tokens += 120
        usage.total_tokens = usage.prompt_tokens + usage.completion_tokens
        if response_model is NavigationDecision:
            self.nav_prompts.append(user)
            urls = [ln.split()[1] for ln in user.splitlines() if ln.startswith("- ") and "leadership" in ln]
            return NavigationDecision(needs_more_pages=bool(urls), urls_to_visit=urls[:1],
                                      reasoning="Leadership page should list founders.")
        self.contexts.append(user)
        leaders = []
        if "Jane Rivera" in user:
            leaders = [
                TeamMember(name="Jane Rivera", title="Co-founder & CEO",
                           linkedin_url="https://www.linkedin.com/in/jane-rivera-acme"),
                TeamMember(name="Omar Haddad", title="Co-founder & CTO"),  # URL must be joined from page
                TeamMember(name="Li Wei", title="VP Engineering"),
                TeamMember(name="Ghost Person", title="CFO",  # not on the page -> must be dropped
                           linkedin_url="https://www.linkedin.com/in/ghost"),
            ]
        return CompanyExtraction(
            company_name="Acme" if "Acme" in user else "Slowco",
            company_overview="Acme provides rocket APIs for backend developers. It lets teams launch and track "
                             "rockets with one API.",
            target_audience="Backend developers at startups and enterprises",
            icp_segments=["Startups", "Enterprise engineering teams"],
            contact_emails=["hello@acme.dev", "invented@acme.dev"],
            key_leadership=leaders,
            confidence_score=0.8 if leaders else 0.5,
            missing_information=[] if leaders else ["key_leadership"],
        )


@pytest.fixture
def fake_llm():
    return FakeLLM()
