import json
from dataclasses import dataclass
from decimal import Decimal

import httpx
import pytest

from wealth_advisor.errors import ConfigurationError, PermanentToolError, TransientToolError
from wealth_advisor.models import RiskProfile
from wealth_advisor.tools.base import RetryPolicy, Tool, ToolExecutor, ToolRequest
from wealth_advisor.tools.contracts import FetchCrmProfile, LoadPortfolio
from wealth_advisor.tools.crm import FetchCrmProfileTool
from wealth_advisor.tools.http import JsonHttpClient
from wealth_advisor.tools.portfolio import LoadPortfolioTool, PortfolioParser


@dataclass(frozen=True)
class Ping(ToolRequest[str]):
    pass


class ScriptedTool(Tool[Ping, str]):
    """Raises or returns each outcome in turn."""

    name = "scripted"
    request_type = Ping

    def __init__(self, *outcomes) -> None:
        self.outcomes = list(outcomes)

    def execute(self, request):
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class TestToolExecutor:
    @staticmethod
    def executor(tool, waits=None) -> ToolExecutor:
        waits = [] if waits is None else waits
        return ToolExecutor([tool], RetryPolicy(max_attempts=3), sleep=waits.append)

    def test_retries_until_a_transient_failure_clears(self):
        waits: list[float] = []
        tool = ScriptedTool(TransientToolError("x"), TransientToolError("x"), "pong")
        assert self.executor(tool, waits).invoke(Ping()) == "pong"
        assert len(waits) == 2

    def test_gives_up_after_the_last_attempt(self):
        tool = ScriptedTool(*[TransientToolError("x")] * 4)
        with pytest.raises(TransientToolError):
            self.executor(tool).invoke(Ping())
        assert len(tool.outcomes) == 1

    def test_does_not_retry_once_the_time_budget_is_spent(self):
        tool = ScriptedTool(TransientToolError("x"), "pong")
        policy = RetryPolicy(max_attempts=3, budget_seconds=0)
        with pytest.raises(TransientToolError):
            ToolExecutor([tool], policy, sleep=lambda _: None).invoke(Ping())
        assert tool.outcomes == ["pong"]

    @pytest.mark.parametrize("error", [PermanentToolError("x"), ValueError("bug")])
    def test_never_retries_other_failures(self, error):
        tool = ScriptedTool(error, "pong")
        with pytest.raises(type(error)):
            self.executor(tool).invoke(Ping())
        assert tool.outcomes == ["pong"]

    def test_rejects_unknown_requests_and_duplicate_tools(self):
        with pytest.raises(ConfigurationError):
            ToolExecutor([], RetryPolicy()).invoke(Ping())
        with pytest.raises(ConfigurationError):
            ToolExecutor([ScriptedTool(), ScriptedTool()], RetryPolicy())

    def test_backoff_grows_and_is_capped(self):
        policy = RetryPolicy(base_delay_seconds=1, max_delay_seconds=3)
        for attempt, ceiling in ((1, 1), (2, 2), (3, 3), (9, 3)):
            assert all(0 <= policy.delay(attempt) <= ceiling for _ in range(50))


class TestCrm:
    BODY = {  # noqa: RUF012
        "client_id": "C100",
        "risk_profile": "growth",
        "relationship_manager": "RM-1",
        "email": "person@example.com",
    }

    @staticmethod
    def fetch(handler):
        http = httpx.Client(base_url="https://crm.test", transport=httpx.MockTransport(handler))
        return FetchCrmProfileTool(JsonHttpClient("CRM", http)).execute(FetchCrmProfile("C100"))

    def test_keeps_only_the_fields_it_needs(self):
        profile = self.fetch(lambda _: httpx.Response(200, json=self.BODY))
        assert profile.risk_profile is RiskProfile.GROWTH
        assert "person@example.com" not in profile.model_dump_json()

    @pytest.mark.parametrize("status", [429, 500, 503])
    def test_temporary_statuses_can_be_retried(self, status):
        with pytest.raises(TransientToolError):
            self.fetch(lambda _: httpx.Response(status))

    @pytest.mark.parametrize("status", [302, 401, 404])
    def test_other_statuses_cannot(self, status):
        with pytest.raises(PermanentToolError):
            self.fetch(lambda _: httpx.Response(status))

    @pytest.mark.parametrize("error", [httpx.ReadTimeout, httpx.ConnectError])
    def test_network_errors_can_be_retried(self, error):
        def fail(_):
            raise error("no answer")

        with pytest.raises(TransientToolError):
            self.fetch(fail)

    @pytest.mark.parametrize(
        "response",
        [
            httpx.Response(200, text="<html>"),
            httpx.Response(200, json=[]),
            httpx.Response(200, json={**BODY, "risk_profile": "reckless"}),
            httpx.Response(200, json={**BODY, "client_id": "C999"}),
        ],
        ids=["not JSON", "wrong shape", "unknown profile", "another client"],
    )
    def test_rejects_answers_it_cannot_trust(self, response):
        with pytest.raises(PermanentToolError):
            self.fetch(lambda _: response)


class TestPortfolioLoading:
    HEADER = {  # noqa: RUF012
        "client_id": "C100",
        "base_currency": "USD",
        "period_start": "2026-01-01",
        "as_of": "2026-12-31",
        "cash_balance": "1000.00",
        "holdings": [],
        "transactions": [],
    }
    ROW = {  # noqa: RUF012
        "transaction_id": "T1",
        "booked_on": "2026-06-01",
        "direction": "debit",
        "category": "living",
        "counterparty": "Shop",
        "amount": "10.00",
        "currency": "USD",
    }

    @pytest.fixture
    def load(self, tmp_path):
        def _load(content):
            text = content if isinstance(content, str) else json.dumps(content)
            (tmp_path / "C100.json").write_text(text)
            tool = LoadPortfolioTool(tmp_path, PortfolioParser("USD"))
            return tool.execute(LoadPortfolio("C100"))

        return _load

    def test_keeps_amounts_exact(self, load):
        text = json.dumps({**self.HEADER, "transactions": [{**self.ROW, "amount": 0.1}]})
        [transaction] = load(text).portfolio.transactions
        assert transaction.amount == Decimal("0.1")

    @pytest.mark.parametrize(
        "change",
        [
            {"amount": "0"},
            {"amount": "-5"},
            {"amount": "1.001"},
            {"amount": True},
            {"currency": "EUR"},
            {"booked_on": "2027-01-01"},
            {"booked_on": "2025-12-31"},
            {"direction": "sideways"},
            {"counterparty": " "},
            {"extra": 1},
        ],
        ids=str,
    )
    def test_sets_aside_a_bad_row_and_reports_it(self, load, change):
        bad = {**self.ROW, "transaction_id": "T2", **change}
        loaded = load({**self.HEADER, "transactions": [self.ROW, bad]})
        assert [item.transaction_id for item in loaded.portfolio.transactions] == ["T1"]
        assert [issue.record for issue in loaded.issues] == ["T2"]

    def test_counts_a_repeated_record_once(self, load):
        loaded = load({**self.HEADER, "transactions": [self.ROW, self.ROW]})
        assert len(loaded.portfolio.transactions) == len(loaded.issues) == 1

    def test_never_repeats_a_rejected_value(self, load):
        bad = {**self.ROW, "amount": "secret-amount"}
        loaded = load({**self.HEADER, "transactions": [bad, "secret-row"]})
        assert len(loaded.issues) == 2
        assert "secret" not in str(loaded.issues)

    def test_a_lost_holding_makes_the_total_unknown(self, load):
        cash = {"symbol": "Money market", "asset_class": "cash", "market_value": "5"}
        portfolio = load({**self.HEADER, "holdings": [cash]}).portfolio
        assert portfolio.total_wealth is None

    def test_missing_cash_is_reported(self, load):
        header = {name: value for name, value in self.HEADER.items() if name != "cash_balance"}
        assert "cash_balance" in load(header).issues[0].message

    @pytest.mark.parametrize(
        "content",
        [
            "{broken",
            "[]",
            '{"cash_balance": NaN}',
            {**HEADER, "client_id": "C999"},
            {**HEADER, "base_currency": "EUR"},
            {**HEADER, "as_of": "2025-01-01"},
            {**HEADER, "cash_balence": "1"},
            {**HEADER, "transactions": None},
        ],
        ids=[
            "invalid JSON",
            "not an object",
            "NaN",
            "another client",
            "unsupported currency",
            "reversed period",
            "misspelled field",
            "no transactions list",
        ],
    )
    def test_stops_when_the_file_cannot_be_trusted(self, load, content):
        with pytest.raises(PermanentToolError):
            load(content)
