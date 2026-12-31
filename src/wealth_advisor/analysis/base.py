"""Shared building blocks for anomaly checks."""

import hashlib
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import ROUND_HALF_EVEN, Decimal
from statistics import median
from typing import ClassVar

from wealth_advisor.config import AnalysisPolicy
from wealth_advisor.models import (
    CheckName,
    ClientPortfolio,
    CrmProfile,
    Direction,
    Evidence,
    Finding,
    Severity,
    Transaction,
)

CENT = Decimal("0.01")


def rounded(value: Decimal) -> Decimal:
    """Round for display only. Comparisons always use the exact value."""
    return value.quantize(CENT, rounding=ROUND_HALF_EVEN)


@dataclass(frozen=True, slots=True)
class AnalysisContext:
    portfolio: ClientPortfolio
    profile: CrmProfile | None
    policy: AnalysisPolicy

    @property
    def currency(self) -> str:
        return self.portfolio.base_currency

    def is_recent(self, transaction: Transaction) -> bool:
        window = timedelta(days=self.policy.review_window_days)
        return transaction.booked_on > self.portfolio.as_of - window


class AnomalyDetector(ABC):
    """One independent check. Add a check by adding a subclass."""

    check: ClassVar[CheckName]

    @abstractmethod
    def detect(self, context: AnalysisContext) -> list[Finding]:
        """Return findings, or raise InsufficientDataError when the check cannot run."""

    def _finding(
        self,
        context: AnalysisContext,
        *,
        severity: Severity,
        title: str,
        detail: str,
        evidence: list[Evidence],
        transaction_ids: tuple[str, ...] = (),
    ) -> Finding:
        identity = "|".join([context.portfolio.client_id, self.check, *sorted(transaction_ids)])
        return Finding(
            fingerprint=hashlib.sha256(identity.encode()).hexdigest()[:16],
            check=self.check,
            severity=severity,
            title=title,
            detail=detail,
            evidence=tuple(evidence),
            transaction_ids=transaction_ids,
        )


class RobustBaseline:
    """Scores amounts by distance from the median, so one large value cannot hide itself.

    Uses the modified z-score of Iglewicz and Hoaglin. When more than half the values are
    identical the median deviation is zero, and the mean deviation is used instead.
    """

    def __init__(self, amounts: list[Decimal]) -> None:
        self.size = len(amounts)
        self.median = median(amounts)
        deviations = [abs(amount - self.median) for amount in amounts]
        median_scale = median(deviations) * Decimal("1.482602")
        mean_scale = sum(deviations, Decimal(0)) / self.size * Decimal("1.253314")
        self._scale = median_scale or mean_scale

    def score(self, amount: Decimal) -> Decimal:
        return (amount - self.median) / self._scale if self._scale else Decimal(0)


class MonthlySpending:
    """Spending per complete calendar month, oldest first. Months without spending count as zero."""

    def __init__(self, context: AnalysisContext) -> None:
        portfolio = context.portfolio
        totals: dict[date, Decimal] = {}
        month = portfolio.period_start.replace(day=1)
        while (following := self._next(month)) - timedelta(days=1) <= portfolio.as_of:
            if month >= portfolio.period_start:
                totals[month] = Decimal(0)
            month = following
        for transaction in portfolio.transactions:
            month = transaction.booked_on.replace(day=1)
            is_spending = (
                transaction.direction is Direction.DEBIT
                and transaction.category not in context.policy.non_spending_categories
            )
            if is_spending and month in totals:
                totals[month] += transaction.amount
        self.totals = list(totals.values())

    @staticmethod
    def _next(month: date) -> date:
        return (month + timedelta(days=32)).replace(day=1)
