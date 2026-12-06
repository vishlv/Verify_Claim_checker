from __future__ import annotations
from google.adk.agents.llm_agent import Agent
# fact_agent.py

from dataclasses import asdict, dataclass, field
from datetime import date
from enum import Enum
from typing import Protocol
from urllib.parse import urlparse

# Mock tool implementation
def get_current_time(city: str) -> dict:
    """Returns the current time in a specified city."""
    return {"status": "success", "city": city, "time": "10:30 AM"}

root_agent = Agent(
    model='gemini-flash-latest',
    name='root_agent',
    description="Tells the current time in a specified city.",
    instruction="You are a helpful assistant that tells the current time in cities. Use the 'get_current_time' tool for this purpose.",
    tools=[get_current_time],
)



# ---------- Data models ----------

class VerdictLabel(str, Enum):
    TRUE = "true"
    MOSTLY_TRUE = "mostly_true"
    MIXED = "mixed"
    MOSTLY_FALSE = "mostly_false"
    FALSE = "false"
    UNVERIFIABLE = "unverifiable"


@dataclass
class Claim:
    id: str
    text: str


@dataclass
class Source:
    url: str
    title: str
    publisher: str
    published_date: str | None
    excerpt: str
    is_primary: bool = False


@dataclass
class Check:
    name: str
    passed: bool
    detail: str


@dataclass
class ClaimLedger:
    claim: Claim
    sources: list[Source] = field(default_factory=list)
    checks: list[Check] = field(default_factory=list)
    verdict: VerdictLabel = VerdictLabel.UNVERIFIABLE
    explanation: str = ""


@dataclass
class AgentReport:
    original_text: str
    created_at: str
    claims: list[ClaimLedger]
    timeline: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


# ---------- Provider interfaces ----------

class ClaimSplitter(Protocol):
    def split(self, text: str) -> list[str]: ...


class SearchProvider(Protocol):
    def search(self, query: str, *, max_results: int = 5) -> list[Source]: ...


class EvidenceReviewer(Protocol):
    def assess(
        self, claim: Claim, sources: list[Source]
    ) -> tuple[VerdictLabel, str]: ...


# ---------- Pipeline ----------

class FactAgent:
    def __init__(
        self,
        splitter: ClaimSplitter,
        search: SearchProvider,
        reviewer: EvidenceReviewer,
    ):
        self.splitter = splitter
        self.search = search
        self.reviewer = reviewer

    def run(self, text: str) -> AgentReport:
        timeline: list[str] = []

        # 01 Split: turn the input into independently checkable claims.
        claim_texts = self.splitter.split(text)
        claims = [
            Claim(id=f"C{i:02d}", text=claim_text)
            for i, claim_text in enumerate(claim_texts, start=1)
        ]
        timeline.append(f"Split input into {len(claims)} checkable claim(s).")

        # 02 Ledger: create one evidence record per claim.
        ledger = [ClaimLedger(claim=claim) for claim in claims]
        timeline.append("Created an evidence ledger for each claim.")

        # 03 Trace: search for evidence and retain source metadata.
        for row in ledger:
            row.sources = self.search.search(row.claim.text, max_results=6)
            timeline.append(
                f"{row.claim.id}: collected {len(row.sources)} source(s)."
            )

        # 04 Verify: run mechanical checks on the source records.
        for row in ledger:
            row.checks = self._verify_sources(row.sources)
            timeline.append(
                f"{row.claim.id}: completed {len(row.checks)} source checks."
            )

        # 05 Verdict: assess only claims with evidence; otherwise abstain.
        for row in ledger:
            usable_sources = [
                source for source in row.sources
                if source.url and source.excerpt.strip()
            ]
            if usable_sources:
                row.verdict, row.explanation = self.reviewer.assess(
                    row.claim, usable_sources
                )
            else:
                row.verdict = VerdictLabel.UNVERIFIABLE
                row.explanation = (
                    "No usable source excerpts were retrieved, so the claim "
                    "cannot be assessed from the available evidence."
                )
            timeline.append(f"{row.claim.id}: verdict is {row.verdict.value}.")

        # 06 Show: return a structured report suitable for a UI or API.
        return AgentReport(
            original_text=text,
            created_at=date.today().isoformat(),
            claims=ledger,
            timeline=timeline,
        )

    @staticmethod
    def _verify_sources(sources: list[Source]) -> list[Check]:
        checks: list[Check] = []

        for source in sources:
            parsed = urlparse(source.url)
            checks.extend([
                Check(
                    name="valid_url",
                    passed=parsed.scheme in {"http", "https"} and bool(parsed.netloc),
                    detail=f"{source.title}: URL has a valid web scheme and host.",
                ),
                Check(
                    name="publisher_present",
                    passed=bool(source.publisher.strip()),
                    detail=f"{source.title}: publisher metadata is present.",
                ),
                Check(
                    name="excerpt_present",
                    passed=bool(source.excerpt.strip()),
                    detail=f"{source.title}: retrieved excerpt is present.",
                ),
                Check(
                    name="date_format",
                    passed=(
                        source.published_date is None
                        or _is_iso_date(source.published_date)
                    ),
                    detail=(
                        f"{source.title}: publication date is either absent "
                        "or formatted YYYY-MM-DD."
                    ),
                ),
            ])

        return checks


def _is_iso_date(value: str) -> bool:
    try:
        date.fromisoformat(value)
        return True
    except ValueError:
        return False


# ---------- Minimal demo adapters ----------

class SimpleSplitter:
    """Demo only. Replace with an LLM-backed splitter for complex input."""

    def split(self, text: str) -> list[str]:
        return [
            part.strip()
            for part in text.replace("?", ".").split(".")
            if part.strip()
        ]


class EmptySearch:
    """Replace with a search API adapter that returns Source objects."""

    def search(self, query: str, *, max_results: int = 5) -> list[Source]:
        return []


class AbstainingReviewer:
    """Safe default until a grounded evidence reviewer is connected."""

    def assess(
        self, claim: Claim, sources: list[Source]
    ) -> tuple[VerdictLabel, str]:
        return (
            VerdictLabel.UNVERIFIABLE,
            "A reviewer has not been connected to assess the retrieved evidence.",
        )


if __name__ == "__main__":
    agent = FactAgent(
        splitter=SimpleSplitter(),
        search=EmptySearch(),
        reviewer=AbstainingReviewer(),
    )
    report = agent.run("The city opened a new library last year.")
    import json
    print(json.dumps(report.to_dict(), indent=2))
