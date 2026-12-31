"""The orchestrator: decides which agent acts next and owns the life of a run."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, cast
from uuid import uuid4

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, StateSnapshot, interrupt
from langsmith import tracing_context

from wealth_advisor.agents.advisor import AdvisorAgent
from wealth_advisor.agents.analyzer import AnalyzerAgent
from wealth_advisor.agents.base import Agent
from wealth_advisor.agents.data_fetcher import DataFetcherAgent
from wealth_advisor.errors import RunNotFoundError, RunStateError
from wealth_advisor.memory import InsightStore
from wealth_advisor.models import AdvisoryReport, ReviewDecision
from wealth_advisor.observability import EventLogger, RunContext
from wealth_advisor.reporting import ReportBuilder, ReviewPolicy
from wealth_advisor.state import RunState, StateUpdate

ORCHESTRATOR = "orchestrator"
HUMAN_REVIEW = "human_review"
FINALIZE = "finalize"


@dataclass(frozen=True, slots=True)
class Route:
    next_step: str
    reason: str


class Router:
    """Chooses the next step from the state alone, so every decision can be replayed."""

    def __init__(self, review_policy: ReviewPolicy) -> None:
        self._review_policy = review_policy

    def decide(self, state: RunState) -> Route:
        if "failure" in state:
            return Route(FINALIZE, f"{state['failure'].stage} failed")
        if "portfolio" not in state:
            return Route(DataFetcherAgent.name, "client data has not been loaded")
        if "analysis" not in state:
            return Route(AnalyzerAgent.name, "client data has not been analyzed")
        if "draft" not in state:
            return Route(AdvisorAgent.name, "findings have no recommendations yet")
        if "review" not in state and (reasons := self._review_policy.reasons(state)):
            return Route(HUMAN_REVIEW, "; ".join(reasons))
        return Route(FINALIZE, "nothing is left to do")


class Orchestrator:
    """Runs the agents as a hub and spoke graph: every agent reports back to the router.

    The state is saved after each step, so a run can wait days for a reviewer or
    continue in another process after a crash.
    """

    _MAX_STEPS = 20

    def __init__(
        self,
        agents: tuple[DataFetcherAgent, AnalyzerAgent, AdvisorAgent],
        review_policy: ReviewPolicy,
        report_builder: ReportBuilder,
        insights: InsightStore,
        checkpointer: BaseCheckpointSaver[Any],
    ) -> None:
        self._router = Router(review_policy)
        self._reports = report_builder
        self._insights = insights
        self._log = EventLogger(ORCHESTRATOR)
        self._graph = self._build_graph(agents).compile(checkpointer=checkpointer)

    def run(self, client_id: str) -> AdvisoryReport:
        """Start a run. The report is unreleased if a person has to review it first."""
        run_id = uuid4().hex
        with RunContext.bind(run_id=run_id, client_id=client_id):
            self._log.info("run_started")
            return self._advance(run_id, {"run_id": run_id, "client_id": client_id, "issues": []})

    def review(self, run_id: str, decision: ReviewDecision) -> AdvisoryReport:
        """Apply a reviewer's decision to a waiting run and finish it."""
        snapshot = self._load(run_id)
        if not snapshot.interrupts:
            problem = "stopped early, resume it first" if snapshot.next else "is already finished"
            raise RunStateError(f"run {run_id} is not waiting for review: it {problem}")
        with RunContext.bind(run_id=run_id, client_id=snapshot.values["client_id"]):
            self._log.info("review_received", action=decision.action)
            report = self._advance(run_id, Command(resume=decision.model_dump(mode="json")))
        # Another reviewer may have decided between the check above and this call.
        if report.review.decision != decision:
            raise RunStateError(f"run {run_id} was already decided by another reviewer")
        return report

    def resume(self, run_id: str) -> AdvisoryReport:
        """Continue a run that stopped part way, from its last completed step."""
        snapshot = self._load(run_id)
        if snapshot.interrupts:
            raise RunStateError(f"run {run_id} is waiting for review")
        if not snapshot.next:
            raise RunStateError(f"run {run_id} is already finished")
        with RunContext.bind(run_id=run_id, client_id=snapshot.values["client_id"]):
            self._log.info("run_resumed", next_step=snapshot.next[0])
            return self._advance(run_id, None)

    def _advance(
        self, run_id: str, graph_input: Mapping[str, Any] | Command[Any] | None
    ) -> AdvisoryReport:
        # Tracing would send client data to an outside service, whatever the environment says.
        with tracing_context(enabled=False):
            state = cast(
                RunState,
                self._graph.invoke(cast(Any, graph_input), self._config(run_id), durability="sync"),
            )
        if "report" in state:
            return state["report"]
        self._log.info("run_waiting_for_review")
        return self._reports.build(state)

    def _load(self, run_id: str) -> StateSnapshot:
        snapshot = self._graph.get_state(self._config(run_id))
        if not snapshot.values:
            raise RunNotFoundError(f"no run has the ID {run_id}")
        return snapshot

    def _config(self, run_id: str) -> RunnableConfig:
        return {"configurable": {"thread_id": run_id}, "recursion_limit": self._MAX_STEPS}

    def _build_graph(self, agents: tuple[Agent, ...]) -> StateGraph[RunState]:
        graph = StateGraph(RunState)
        graph.add_node(ORCHESTRATOR, self._route)
        graph.add_node(HUMAN_REVIEW, self._await_review)
        graph.add_node(FINALIZE, self._finalize)
        graph.add_edge(START, ORCHESTRATOR)
        graph.add_edge(HUMAN_REVIEW, ORCHESTRATOR)
        graph.add_edge(FINALIZE, END)
        for agent in agents:
            graph.add_node(agent.name, agent)
            graph.add_edge(agent.name, ORCHESTRATOR)
        steps = [agent.name for agent in agents] + [HUMAN_REVIEW, FINALIZE]
        graph.add_conditional_edges(ORCHESTRATOR, lambda state: state["next_step"], steps)
        return graph

    def _route(self, state: RunState) -> StateUpdate:
        route = self._router.decide(state)
        self._log.info("route_decided", next_step=route.next_step, reason=route.reason)
        return {"next_step": route.next_step}

    def _await_review(self, state: RunState) -> StateUpdate:
        return {"review": ReviewDecision.model_validate(interrupt("review required"))}

    def _finalize(self, state: RunState) -> StateUpdate:
        report = self._insights.record(self._reports.build(state))
        self._log.info(
            "run_finished",
            status=report.status,
            review=report.review.status,
            released=report.released,
            findings=len(report.findings),
        )
        return {"report": report}
