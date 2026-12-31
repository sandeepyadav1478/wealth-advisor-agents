"""Domain models shared by every layer. Money is always Decimal, never float."""

from datetime import UTC, date, datetime
from decimal import Decimal
from enum import StrEnum
from typing import Annotated, Self

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, StringConstraints, model_validator

ClientId = Annotated[str, StringConstraints(pattern=r"^[A-Z0-9]{1,16}$")]
CurrencyCode = Annotated[str, StringConstraints(pattern=r"^[A-Z]{3}$")]
NonEmptyText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Money = Annotated[Decimal, Field(max_digits=18, decimal_places=2)]


class DomainModel(BaseModel):
    """Immutable, rejects unknown fields, and keeps client data out of error messages."""

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)


class Direction(StrEnum):
    DEBIT = "debit"
    CREDIT = "credit"


class AssetClass(StrEnum):
    EQUITY = "equity"
    FIXED_INCOME = "fixed_income"
    ALTERNATIVES = "alternatives"
    CASH = "cash"


class RiskProfile(StrEnum):
    CONSERVATIVE = "conservative"
    BALANCED = "balanced"
    GROWTH = "growth"


class Severity(StrEnum):
    MEDIUM = "medium"
    HIGH = "high"


class CheckName(StrEnum):
    UNUSUAL_AMOUNT = "unusual_amount"
    DUPLICATE_PAYMENT = "duplicate_payment"
    SPENDING_TREND = "spending_trend"
    ALLOCATION_DRIFT = "allocation_drift"
    LOW_CASH = "low_cash"


class CheckStatus(StrEnum):
    COMPLETED = "completed"
    SKIPPED = "skipped"
    FAILED = "failed"


class ReportStatus(StrEnum):
    COMPLETE = "complete"
    PARTIAL = "partial"
    FAILED = "failed"


class ReviewAction(StrEnum):
    APPROVE = "approve"
    EDIT = "edit"
    REJECT = "reject"


class ReviewStatus(StrEnum):
    NOT_REQUIRED = "not_required"
    PENDING = "pending"
    APPROVED = "approved"
    EDITED = "edited"
    REJECTED = "rejected"


class SummarySource(StrEnum):
    MODEL = "model"
    TEMPLATE = "template"
    REVIEWER = "reviewer"


class Transaction(DomainModel):
    transaction_id: NonEmptyText
    booked_on: date
    direction: Direction
    category: Annotated[str, StringConstraints(pattern=r"^[a-z_]{1,40}$")]
    counterparty: NonEmptyText
    amount: Annotated[Money, Field(gt=0)]
    currency: CurrencyCode


class Holding(DomainModel):
    symbol: NonEmptyText
    asset_class: AssetClass
    market_value: Annotated[Money, Field(ge=0)]

    @model_validator(mode="after")
    def _cash_is_reported_once(self) -> Self:
        if self.asset_class is AssetClass.CASH:
            raise ValueError("cash must be reported in cash_balance, not as a holding")
        return self


class ClientPortfolio(DomainModel):
    client_id: ClientId
    base_currency: CurrencyCode
    period_start: date
    as_of: date
    cash_balance: Money | None = None
    holdings: tuple[Holding, ...] = ()
    transactions: tuple[Transaction, ...] = ()
    holdings_complete: bool = True

    @property
    def total_wealth(self) -> Decimal | None:
        """Cash plus holdings, or None when either is incomplete."""
        if self.cash_balance is None or not self.holdings_complete:
            return None
        return self.cash_balance + sum((h.market_value for h in self.holdings), Decimal(0))


class CrmProfile(DomainModel):
    """The CRM fields this system needs. Anything else the CRM returns is dropped."""

    model_config = ConfigDict(extra="ignore")

    client_id: ClientId
    risk_profile: RiskProfile
    relationship_manager: NonEmptyText


class DataIssue(DomainModel):
    source: str
    message: str
    record: str | None = None


SCORE = "score"  # unit of statistical scores, which only make sense next to their method


class Evidence(DomainModel):
    """One measured value behind a finding, with the limit it was compared to."""

    label: str
    value: Decimal
    unit: str
    threshold: Decimal | None = None


class FindingHistory(DomainModel):
    times_reported: int = Field(ge=0)
    first_reported_at: AwareDatetime | None = None


class Finding(DomainModel):
    fingerprint: str
    check: CheckName
    severity: Severity
    title: str
    detail: str
    evidence: tuple[Evidence, ...]
    transaction_ids: tuple[str, ...] = ()
    history: FindingHistory | None = None


class CheckOutcome(DomainModel):
    check: CheckName
    status: CheckStatus
    reason: str | None = None


class AnalysisResult(DomainModel):
    checks: tuple[CheckOutcome, ...]
    findings: tuple[Finding, ...]


class Recommendation(DomainModel):
    finding: str
    check: CheckName
    priority: Severity
    action: str


class Summary(DomainModel):
    text: NonEmptyText
    source: SummarySource
    fallback_reason: str | None = None


class AdvisoryDraft(DomainModel):
    recommendations: tuple[Recommendation, ...]
    summary: Summary


class ReviewDecision(DomainModel):
    action: ReviewAction
    reviewer: NonEmptyText
    decided_at: AwareDatetime
    comment: NonEmptyText | None = None
    revised_summary: NonEmptyText | None = None

    @model_validator(mode="after")
    def _decision_is_explained(self) -> Self:
        if self.action is ReviewAction.REJECT and self.comment is None:
            raise ValueError("a rejection needs a comment")
        if (self.action is ReviewAction.EDIT) != (self.revised_summary is not None):
            raise ValueError("a revised summary is required for an edit and only for an edit")
        return self


class Review(DomainModel):
    status: ReviewStatus
    reasons: tuple[str, ...] = ()
    decision: ReviewDecision | None = None


class Failure(DomainModel):
    stage: str
    message: str


class Snapshot(DomainModel):
    currency: CurrencyCode
    cash_balance: Decimal | None
    total_wealth: Decimal | None
    transactions_analyzed: int


class AdvisoryReport(DomainModel):
    schema_version: str = "1.0"
    policy_version: str
    run_id: str
    client_id: str
    generated_at: AwareDatetime
    as_of: date | None
    relationship_manager: str | None
    status: ReportStatus
    released: bool
    highest_severity: Severity | None
    review: Review
    summary: Summary | None
    superseded_summary: Summary | None
    snapshot: Snapshot | None
    findings: tuple[Finding, ...]
    recommendations: tuple[Recommendation, ...]
    checks: tuple[CheckOutcome, ...]
    issues: tuple[DataIssue, ...]
    failure: Failure | None


class Clock:
    """Source of the current time, replaceable in tests."""

    def now(self) -> datetime:
        return datetime.now(UTC)
