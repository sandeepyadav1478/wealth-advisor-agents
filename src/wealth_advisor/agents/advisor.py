"""Turns findings into recommended actions and a short briefing."""

from typing import ClassVar

from wealth_advisor.agents.base import Agent
from wealth_advisor.errors import ToolError, UngroundedSummaryError
from wealth_advisor.models import (
    AdvisoryDraft,
    AnalysisResult,
    CheckName,
    DataIssue,
    Finding,
    Recommendation,
    Severity,
    Summary,
    SummarySource,
)
from wealth_advisor.state import RunState, StateUpdate
from wealth_advisor.tools.base import ToolExecutor
from wealth_advisor.tools.contracts import DraftSummary
from wealth_advisor.tools.summary import GroundingGuard


class ActionCatalogue:
    """Fixed actions per check. The system suggests a conversation, never a trade."""

    _ACTIONS: ClassVar[dict[CheckName, str]] = {
        CheckName.UNUSUAL_AMOUNT: (
            "Confirm with the client that they authorised this transaction and what it was for."
        ),
        CheckName.DUPLICATE_PAYMENT: (
            "Ask the client whether both payments were intended, and request a refund if not."
        ),
        CheckName.SPENDING_TREND: (
            "Review the increase with the client and update the cash-flow plan if it will last."
        ),
        CheckName.ALLOCATION_DRIFT: (
            "Discuss rebalancing towards the target, after checking suitability and tax impact."
        ),
        CheckName.LOW_CASH: (
            "Agree how to rebuild the cash reserve before making any new illiquid investment."
        ),
    }

    def recommend(self, findings: tuple[Finding, ...]) -> tuple[Recommendation, ...]:
        return tuple(
            Recommendation(
                finding=finding.fingerprint,
                check=finding.check,
                priority=finding.severity,
                action=self._ACTIONS[finding.check],
            )
            for finding in findings
        )


class SummaryTemplate:
    """Wording that needs no model."""

    def write(self, findings: tuple[Finding, ...]) -> str:
        if not findings:
            return "The completed checks found nothing that needs attention."
        high = sum(finding.severity is Severity.HIGH for finding in findings)
        noun = "finding needs" if len(findings) == 1 else "findings need"
        opening = f"{len(findings)} {noun} attention, {high} of high severity."
        return " ".join([opening, *(f"{item.title}: {item.detail}" for item in findings)])

    def coverage(self, analysis: AnalysisResult, issues: list[DataIssue]) -> str:
        """Say what the analysis could not cover, so silence is never read as a clean result."""
        gaps = [
            f"The {check.check.replace('_', ' ')} check did not run: {check.reason}."
            for check in analysis.checks
            if check.reason
        ]
        if excluded := sum(issue.record is not None for issue in issues):
            noun = "record was" if excluded == 1 else "records were"
            gaps.append(f"{excluded} invalid {noun} left out.")
        return " ".join(gaps)


class AdvisorAgent(Agent):
    """Code decides the facts and actions. A model may only word them, and is checked."""

    name: ClassVar[str] = "advisor"

    def __init__(
        self,
        tools: ToolExecutor,
        actions: ActionCatalogue,
        template: SummaryTemplate,
        guard: GroundingGuard,
    ) -> None:
        super().__init__(tools)
        self._actions = actions
        self._template = template
        self._guard = guard

    def handle(self, state: RunState) -> StateUpdate:
        analysis = state["analysis"]
        recommendations = self._actions.recommend(analysis.findings)
        summary = self._summarize(DraftSummary(analysis.findings, recommendations))
        if coverage := self._template.coverage(analysis, state["issues"]):
            summary = summary.model_copy(update={"text": f"{summary.text} {coverage}"})
        self._log.info("summary_ready", source=summary.source)
        return {"draft": AdvisoryDraft(recommendations=recommendations, summary=summary)}

    def _summarize(self, request: DraftSummary) -> Summary:
        fallback_reason: str | None = None
        if request.findings and self._tools.supports(DraftSummary):
            try:
                text = self._tools.invoke(request)
                self._guard.verify(text, request)
                return Summary(text=text, source=SummarySource.MODEL)
            except (ToolError, UngroundedSummaryError) as error:
                fallback_reason = str(error)
                self._log.warning("using_template_summary", reason=fallback_reason)
        return Summary(
            text=self._template.write(request.findings),
            source=SummarySource.TEMPLATE,
            fallback_reason=fallback_reason,
        )
