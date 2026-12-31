"""Builds the report and decides when a person must approve it."""

from typing import ClassVar

from wealth_advisor.config import AnalysisPolicy
from wealth_advisor.models import (
    AdvisoryReport,
    CheckStatus,
    Clock,
    ReportStatus,
    Review,
    ReviewAction,
    ReviewStatus,
    Severity,
    Snapshot,
    Summary,
    SummarySource,
)
from wealth_advisor.state import RunState


class ReviewPolicy:
    """A person decides when a finding is serious, a check is missing, or a model wrote the text."""

    def reasons(self, state: RunState) -> tuple[str, ...]:
        if "failure" in state:
            return ()
        reasons: list[str] = []
        high = sum(item.severity is Severity.HIGH for item in state["analysis"].findings)
        if high:
            reasons.append(f"high-severity findings: {high}")
        if self.is_incomplete(state):
            reasons.append("the analysis is incomplete")
        if "draft" in state and state["draft"].summary.source is SummarySource.MODEL:
            reasons.append("a model wrote the summary")
        return tuple(reasons)

    @staticmethod
    def is_incomplete(state: RunState) -> bool:
        return bool(state["issues"]) or any(
            check.status is not CheckStatus.COMPLETED for check in state["analysis"].checks
        )


class ReportBuilder:
    _STATUS_AFTER: ClassVar[dict[ReviewAction, ReviewStatus]] = {
        ReviewAction.APPROVE: ReviewStatus.APPROVED,
        ReviewAction.EDIT: ReviewStatus.EDITED,
        ReviewAction.REJECT: ReviewStatus.REJECTED,
    }
    _RELEASED = frozenset({ReviewStatus.NOT_REQUIRED, ReviewStatus.APPROVED, ReviewStatus.EDITED})

    def __init__(self, policy: AnalysisPolicy, review_policy: ReviewPolicy, clock: Clock) -> None:
        self._policy = policy
        self._review_policy = review_policy
        self._clock = clock

    def build(self, state: RunState) -> AdvisoryReport:
        portfolio, profile = state.get("portfolio"), state.get("profile")
        analysis, draft = state.get("analysis"), state.get("draft")
        failure = state.get("failure")
        status, review = self._status(state), self._review(state)
        summary, superseded = self._summary(state)
        findings = analysis.findings if analysis else ()
        severities = {finding.severity for finding in findings}
        return AdvisoryReport(
            policy_version=self._policy.version,
            run_id=state["run_id"],
            client_id=state["client_id"],
            generated_at=self._clock.now(),
            as_of=portfolio.as_of if portfolio else None,
            relationship_manager=profile.relationship_manager if profile else None,
            status=status,
            released=status is not ReportStatus.FAILED and review.status in self._RELEASED,
            highest_severity=next(
                (level for level in reversed(Severity) if level in severities), None
            ),
            review=review,
            summary=summary,
            superseded_summary=superseded,
            snapshot=Snapshot(
                currency=portfolio.base_currency,
                cash_balance=portfolio.cash_balance,
                total_wealth=portfolio.total_wealth,
                transactions_analyzed=len(portfolio.transactions),
            )
            if portfolio
            else None,
            findings=findings,
            recommendations=draft.recommendations if draft else (),
            checks=analysis.checks if analysis else (),
            issues=tuple(state.get("issues", ())),
            failure=failure,
        )

    def _status(self, state: RunState) -> ReportStatus:
        if "failure" in state:
            return ReportStatus.FAILED
        is_partial = self._review_policy.is_incomplete(state)
        return ReportStatus.PARTIAL if is_partial else ReportStatus.COMPLETE

    def _review(self, state: RunState) -> Review:
        reasons = self._review_policy.reasons(state)
        decision = state.get("review")
        if decision:
            status = self._STATUS_AFTER[decision.action]
        else:
            status = ReviewStatus.PENDING if reasons else ReviewStatus.NOT_REQUIRED
        return Review(status=status, reasons=reasons, decision=decision)

    @staticmethod
    def _summary(state: RunState) -> tuple[Summary | None, Summary | None]:
        """Return the summary to use and, after an edit, the one it replaced."""
        draft, decision = state.get("draft"), state.get("review")
        current = draft.summary if draft else None
        if decision and decision.revised_summary:
            revised = Summary(text=decision.revised_summary, source=SummarySource.REVIEWER)
            return revised, current
        return current, None
