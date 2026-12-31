"""Short-term memory: everything one run knows, saved after every step."""

import operator
from typing import Annotated, TypedDict

from wealth_advisor.models import (
    AdvisoryDraft,
    AdvisoryReport,
    AnalysisResult,
    ClientPortfolio,
    CrmProfile,
    DataIssue,
    Failure,
    ReviewDecision,
)


class RunIdentity(TypedDict):
    run_id: str
    client_id: str


class RunState(RunIdentity, total=False):
    next_step: str
    portfolio: ClientPortfolio
    profile: CrmProfile | None
    issues: Annotated[list[DataIssue], operator.add]
    analysis: AnalysisResult
    draft: AdvisoryDraft
    review: ReviewDecision
    failure: Failure
    report: AdvisoryReport


class StateUpdate(TypedDict, total=False):
    """The part of the state a step may change. Run and client IDs are fixed."""

    next_step: str
    portfolio: ClientPortfolio
    profile: CrmProfile | None
    issues: list[DataIssue]
    analysis: AnalysisResult
    draft: AdvisoryDraft
    review: ReviewDecision
    failure: Failure
    report: AdvisoryReport
