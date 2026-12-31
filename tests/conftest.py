"""Shared builders. Tests replace only the clock, the network and the storage location."""

import json
from collections.abc import Callable, Iterator
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path

import httpx
import pytest

from wealth_advisor.application import Application
from wealth_advisor.config import AnalysisPolicy, LlmSettings, Settings
from wealth_advisor.models import (
    AssetClass,
    ClientPortfolio,
    Clock,
    CrmProfile,
    Direction,
    Holding,
    ReviewAction,
    ReviewDecision,
    RiskProfile,
    Transaction,
)
from wealth_advisor.tools.base import RetryPolicy

ROOT = Path(__file__).parent.parent
NOW = datetime(2027, 1, 1, 9, 0, tzinfo=UTC)


class FixedClock(Clock):
    def now(self) -> datetime:
        return NOW


class PortfolioBuilder:
    """Builds a 2026 portfolio one transaction at a time."""

    def __init__(self) -> None:
        self.transactions: list[Transaction] = []
        self.holdings: list[Holding] = []
        self.cash: Decimal | None = Decimal("100000")
        self.start = date(2026, 1, 1)
        self.end = date(2026, 12, 31)

    def pay(self, month: int, day: int, amount: str, category="living", to="Shop"):
        return self._add(Direction.DEBIT, month, day, amount, category, to)

    def receive(self, month: int, day: int, amount: str, category="income", source="Employer"):
        return self._add(Direction.CREDIT, month, day, amount, category, source)

    def pay_monthly(self, amount: str, months=range(1, 13), **kwargs):
        for month in months:
            self.pay(month, 5, amount, **kwargs)
        return self

    def hold(self, asset_class: AssetClass, value: str):
        self.holdings.append(
            Holding(symbol=asset_class, asset_class=asset_class, market_value=Decimal(value))
        )
        return self

    def build(self) -> ClientPortfolio:
        return ClientPortfolio(
            client_id="C100",
            base_currency="USD",
            period_start=self.start,
            as_of=self.end,
            cash_balance=self.cash,
            holdings=tuple(self.holdings),
            transactions=tuple(self.transactions),
        )

    def _add(self, direction, month, day, amount, category, counterparty):
        self.transactions.append(
            Transaction(
                transaction_id=f"T{len(self.transactions) + 1}",
                booked_on=date(2026, month, day),
                direction=direction,
                category=category,
                counterparty=counterparty,
                amount=Decimal(amount),
                currency="USD",
            )
        )
        return self


@pytest.fixture
def policy() -> AnalysisPolicy:
    return AnalysisPolicy.load(ROOT / "config/policy.toml")


@pytest.fixture
def portfolio() -> PortfolioBuilder:
    return PortfolioBuilder()


@pytest.fixture
def profile() -> CrmProfile:
    return CrmProfile(
        client_id="C100", risk_profile=RiskProfile.BALANCED, relationship_manager="RM-1"
    )


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        clients_dir=ROOT / "data/clients",
        crm_responses=ROOT / "data/crm_responses.json",
        policy_path=ROOT / "config/policy.toml",
        state_dir=tmp_path / "var",
    )


@pytest.fixture
def open_app(settings: Settings) -> Iterator[Callable[..., Application]]:
    """Open applications that share one state directory, as separate processes would."""
    opened: list[Application] = []

    def _open(**overrides) -> Application:
        options = {
            "clock": FixedClock(),
            "retry_policy": RetryPolicy(base_delay_seconds=0),
            **overrides,
        }
        application = Application(options.pop("settings", settings), **options)
        opened.append(application)
        return application

    yield _open
    for application in opened:
        application.close()


@pytest.fixture
def llm_settings(settings: Settings) -> Settings:
    llm = LlmSettings(base_url="https://llm.example/v1", api_key="secret-key", model="test-model")
    return settings.model_copy(update={"llm": llm})


class FakeModel:
    """A language model that returns a fixed answer and remembers what it was sent."""

    def __init__(self, answer: str, status: int = 200) -> None:
        self.requests: list[httpx.Request] = []
        self.transport = httpx.MockTransport(self._respond)
        self._answer = answer
        self._status = status

    @property
    def prompts(self) -> str:
        return " ".join(json.dumps(json.loads(request.content)) for request in self.requests)

    def _respond(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        body = {"choices": [{"message": {"content": self._answer}}]}
        return httpx.Response(self._status, json=body)


def decide(action: ReviewAction, **fields) -> ReviewDecision:
    return ReviewDecision(action=action, reviewer="Test Reviewer", decided_at=NOW, **fields)
