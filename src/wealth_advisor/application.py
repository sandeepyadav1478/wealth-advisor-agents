"""Composition root: the only place that knows which implementation is used where."""

import sqlite3
from typing import Any, Self

import httpx
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver

from wealth_advisor import models
from wealth_advisor.agents.advisor import ActionCatalogue, AdvisorAgent, SummaryTemplate
from wealth_advisor.agents.analyzer import AnalyzerAgent
from wealth_advisor.agents.data_fetcher import DataFetcherAgent
from wealth_advisor.analysis.engine import AnomalyEngine
from wealth_advisor.config import AnalysisPolicy, LlmSettings, Settings
from wealth_advisor.memory import SqliteInsightStore
from wealth_advisor.models import Clock
from wealth_advisor.orchestrator import Orchestrator
from wealth_advisor.reporting import ReportBuilder, ReviewPolicy
from wealth_advisor.tools.analysis import DetectAnomaliesTool
from wealth_advisor.tools.base import RetryPolicy, Tool, ToolExecutor
from wealth_advisor.tools.crm import FetchCrmProfileTool, SimulatedCrmTransport
from wealth_advisor.tools.history import RecallFindingsTool
from wealth_advisor.tools.http import JsonHttpClient
from wealth_advisor.tools.portfolio import LoadPortfolioTool, PortfolioParser
from wealth_advisor.tools.summary import DraftSummaryTool, GroundingGuard


class Application:
    """Builds the object graph and closes its connections. Use as a context manager."""

    def __init__(
        self,
        settings: Settings,
        *,
        clock: Clock | None = None,
        retry_policy: RetryPolicy | None = None,
        crm_transport: httpx.BaseTransport | None = None,
        llm_transport: httpx.BaseTransport | None = None,
    ) -> None:
        policy = AnalysisPolicy.load(settings.policy_path)
        settings.state_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        insights = SqliteInsightStore(settings.state_dir / "insights.db")
        crm = JsonHttpClient(
            "CRM",
            httpx.Client(
                base_url="https://crm.example",
                timeout=settings.crm_timeout_seconds,
                transport=crm_transport or SimulatedCrmTransport(settings.crm_responses),
            ),
        )
        self._http_clients = [crm]
        tools: list[Tool[Any, Any]] = [
            LoadPortfolioTool(settings.clients_dir, PortfolioParser(policy.currency)),
            FetchCrmProfileTool(crm),
            DetectAnomaliesTool(AnomalyEngine.with_standard_checks(policy)),
            RecallFindingsTool(insights),
        ]
        if settings.llm:
            llm = self._llm_client(settings.llm, llm_transport)
            self._http_clients.append(llm)
            tools.append(DraftSummaryTool(llm, settings.llm.model))
        executor = ToolExecutor(
            tools, retry_policy or RetryPolicy(max_attempts=settings.max_attempts)
        )
        self._checkpoints = sqlite3.connect(
            settings.state_dir / "checkpoints.db", check_same_thread=False, timeout=10
        )
        review_policy = ReviewPolicy()
        self.orchestrator = Orchestrator(
            agents=(
                DataFetcherAgent(executor),
                AnalyzerAgent(executor),
                AdvisorAgent(executor, ActionCatalogue(), SummaryTemplate(), GroundingGuard()),
            ),
            review_policy=review_policy,
            report_builder=ReportBuilder(policy, review_policy, clock or Clock()),
            insights=insights,
            checkpointer=SqliteSaver(self._checkpoints, serde=self._serializer()),
        )

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        for client in self._http_clients:
            client.close()
        self._checkpoints.close()

    @staticmethod
    def _llm_client(settings: LlmSettings, transport: httpx.BaseTransport | None) -> JsonHttpClient:
        http = httpx.Client(
            base_url=settings.base_url,
            headers={"Authorization": f"Bearer {settings.api_key.get_secret_value()}"},
            timeout=settings.timeout_seconds,
            transport=transport,
        )
        return JsonHttpClient("language model", http)

    @staticmethod
    def _serializer() -> JsonPlusSerializer:
        """Let checkpoints restore this project's models and no other class."""
        allowed = [
            (item.__module__, item.__name__)
            for item in vars(models).values()
            if isinstance(item, type) and item.__module__ == models.__name__
        ]
        return JsonPlusSerializer(allowed_msgpack_modules=allowed)
