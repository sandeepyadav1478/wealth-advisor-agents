"""Checks on individual transactions."""

from collections import defaultdict
from collections.abc import Iterable
from datetime import timedelta
from decimal import Decimal
from typing import ClassVar

from wealth_advisor.analysis.base import AnalysisContext, AnomalyDetector, RobustBaseline, rounded
from wealth_advisor.errors import InsufficientDataError
from wealth_advisor.models import (
    SCORE,
    CheckName,
    Direction,
    Evidence,
    Finding,
    Severity,
    Transaction,
)


class UnusualAmountDetector(AnomalyDetector):
    """Finds recent transactions far larger than the client's normal ones."""

    check: ClassVar[CheckName] = CheckName.UNUSUAL_AMOUNT

    def detect(self, context: AnalysisContext) -> list[Finding]:
        minimum = context.policy.unusual_amount.minimum_history
        by_direction: dict[Direction, list[Transaction]] = defaultdict(list)
        by_category: dict[tuple[Direction, str], list[Transaction]] = defaultdict(list)
        for transaction in context.portfolio.transactions:
            by_direction[transaction.direction].append(transaction)
            by_category[transaction.direction, transaction.category].append(transaction)
        if len(by_direction[Direction.DEBIT]) < minimum:
            raise InsufficientDataError(f"needs at least {minimum} payments")

        findings: list[Finding] = []
        for (direction, category), group in by_category.items():
            peers, comparison = group, f"{category} transactions"
            if len(group) < minimum:
                peers, comparison = by_direction[direction], f"{direction} transactions"
            baseline = RobustBaseline([peer.amount for peer in peers])
            findings.extend(
                self._describe(context, transaction, baseline, comparison)
                for transaction in group
                if context.is_recent(transaction)
                and self._is_unusual(context, transaction.amount, baseline)
            )
        return findings

    def _is_unusual(
        self, context: AnalysisContext, amount: Decimal, baseline: RobustBaseline
    ) -> bool:
        policy = context.policy.unusual_amount
        if amount < policy.minimum_amount:
            return False
        if baseline.size < policy.minimum_history:
            return True
        return (
            amount >= baseline.median * policy.minimum_median_multiple
            and baseline.score(amount) > policy.modified_z_score
        )

    def _describe(
        self,
        context: AnalysisContext,
        transaction: Transaction,
        baseline: RobustBaseline,
        comparison: str,
    ) -> Finding:
        policy = context.policy.unusual_amount
        amount, currency = transaction.amount, context.currency
        kind = "payment" if transaction.direction is Direction.DEBIT else "deposit"
        evidence = [
            Evidence(
                label=f"{kind} amount",
                value=amount,
                unit=currency,
                threshold=policy.minimum_amount,
            )
        ]
        if baseline.size < policy.minimum_history:
            reason = f"There are only {baseline.size} {comparison} to compare it with."
        else:
            reason = (
                f"The median of {baseline.size} {comparison} is "
                f"{rounded(baseline.median):,} {currency}."
            )
            evidence += [
                Evidence(label="median amount", value=rounded(baseline.median), unit=currency),
                Evidence(
                    label="deviation score",
                    value=rounded(baseline.score(amount)),
                    unit=SCORE,
                    threshold=policy.modified_z_score,
                ),
            ]
        return self._finding(
            context,
            severity=self._severity(context, amount),
            title=f"Unusually large {kind}",
            detail=(
                f"{kind.capitalize()} of {amount:,} {currency} on {transaction.booked_on}, "
                f"counterparty {transaction.counterparty}, category {transaction.category}. "
                f"{reason}"
            ),
            evidence=evidence,
            transaction_ids=(transaction.transaction_id,),
        )

    @staticmethod
    def _severity(context: AnalysisContext, amount: Decimal) -> Severity:
        policy = context.policy.unusual_amount
        wealth = context.portfolio.total_wealth
        # Unknown wealth is treated as high so a gap in the data cannot lower the severity.
        if wealth is None or amount >= policy.high_amount:
            return Severity.HIGH
        is_large_share = amount * 100 >= wealth * policy.high_wealth_share_percent
        return Severity.HIGH if is_large_share else Severity.MEDIUM


class DuplicatePaymentDetector(AnomalyDetector):
    """Finds equal payments to the same counterparty within a few days of each other."""

    check: ClassVar[CheckName] = CheckName.DUPLICATE_PAYMENT

    def detect(self, context: AnalysisContext) -> list[Finding]:
        payments = [
            transaction
            for transaction in context.portfolio.transactions
            if transaction.direction is Direction.DEBIT
        ]
        if not payments:
            raise InsufficientDataError("there are no payments to compare")

        groups: dict[tuple[str, Decimal], list[Transaction]] = defaultdict(list)
        for payment in payments:
            if payment.amount >= context.policy.duplicate_payment.minimum_amount:
                groups[payment.counterparty.casefold(), payment.amount].append(payment)
        window = timedelta(days=context.policy.duplicate_payment.window_days)
        return [
            self._describe(context, cluster)
            for group in groups.values()
            for cluster in self._clusters(group, window)
            if len(cluster) > 1 and context.is_recent(cluster[-1])
        ]

    @staticmethod
    def _clusters(group: Iterable[Transaction], window: timedelta) -> list[list[Transaction]]:
        clusters: list[list[Transaction]] = []
        for payment in sorted(group, key=lambda item: (item.booked_on, item.transaction_id)):
            if clusters and payment.booked_on - clusters[-1][-1].booked_on <= window:
                clusters[-1].append(payment)
            else:
                clusters.append([payment])
        return clusters

    def _describe(self, context: AnalysisContext, cluster: list[Transaction]) -> Finding:
        first, last, count = cluster[0], cluster[-1], len(cluster)
        excess = first.amount * (count - 1)
        is_high = excess >= context.policy.duplicate_payment.high_amount
        return self._finding(
            context,
            severity=Severity.HIGH if is_high else Severity.MEDIUM,
            title="Possible duplicate payment",
            detail=(
                f"{count} payments of {first.amount:,} {context.currency} to {first.counterparty} "
                f"between {first.booked_on} and {last.booked_on}."
            ),
            evidence=[
                Evidence(label="payment amount", value=first.amount, unit=context.currency),
                Evidence(label="matching payments", value=Decimal(count), unit="payments"),
                Evidence(label="possible overpayment", value=excess, unit=context.currency),
            ],
            transaction_ids=tuple(payment.transaction_id for payment in cluster),
        )
