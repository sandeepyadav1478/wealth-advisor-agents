"""Checks on the client's overall position."""

from decimal import Decimal
from statistics import median
from typing import ClassVar

from wealth_advisor.analysis.base import AnalysisContext, AnomalyDetector, MonthlySpending, rounded
from wealth_advisor.errors import InsufficientDataError
from wealth_advisor.models import AssetClass, CheckName, Evidence, Finding, Severity


class SpendingTrendDetector(AnomalyDetector):
    """Compares typical recent monthly spending with the months before it.

    Medians are used so that a single large payment is not mistaken for a trend.
    """

    check: ClassVar[CheckName] = CheckName.SPENDING_TREND

    def detect(self, context: AnalysisContext) -> list[Finding]:
        policy = context.policy.spending_trend
        months = MonthlySpending(context).totals
        needed = policy.recent_months + policy.minimum_earlier_months
        if len(months) < needed:
            raise InsufficientDataError(f"needs {needed} complete months, found {len(months)}")
        earlier = median(months[: -policy.recent_months])
        recent = median(months[-policy.recent_months :])
        if earlier == 0:
            raise InsufficientDataError("there is no earlier spending to compare with")

        increase = (recent - earlier) * 100 / earlier
        if increase <= policy.maximum_increase_percent:
            return []
        currency = context.currency
        return [
            self._finding(
                context,
                severity=Severity.MEDIUM,
                title="Spending is rising",
                detail=(
                    f"Typical monthly spending rose {rounded(increase)}%, from "
                    f"{rounded(earlier):,} to {rounded(recent):,} {currency}."
                ),
                evidence=[
                    Evidence(
                        label="increase in monthly spending",
                        value=rounded(increase),
                        unit="%",
                        threshold=policy.maximum_increase_percent,
                    ),
                    Evidence(
                        label="earlier monthly spending", value=rounded(earlier), unit=currency
                    ),
                    Evidence(label="recent monthly spending", value=rounded(recent), unit=currency),
                ],
            )
        ]


class AllocationDriftDetector(AnomalyDetector):
    """Compares the portfolio with the target allocation for the client's risk profile."""

    check: ClassVar[CheckName] = CheckName.ALLOCATION_DRIFT

    def detect(self, context: AnalysisContext) -> list[Finding]:
        portfolio, policy = context.portfolio, context.policy.allocation_drift
        if context.profile is None:
            raise InsufficientDataError("the client's risk profile is unavailable")
        wealth = portfolio.total_wealth
        if wealth is None or portfolio.cash_balance is None:
            raise InsufficientDataError("the cash balance or holdings are incomplete")
        if wealth <= 0:
            raise InsufficientDataError("the portfolio has no positive value")

        values = dict.fromkeys(AssetClass, Decimal(0))
        values[AssetClass.CASH] = portfolio.cash_balance
        for holding in portfolio.holdings:
            values[holding.asset_class] += holding.market_value

        targets = policy.targets[context.profile.risk_profile]
        weights = {asset: value * 100 / wealth for asset, value in values.items()}
        drifts = {asset: abs(weights[asset] - targets[asset]) for asset in AssetClass}
        breached = [asset for asset in AssetClass if drifts[asset] > policy.maximum_drift_points]
        if not breached:
            return []

        evidence: list[Evidence] = []
        parts: list[str] = []
        for asset in breached:
            name = asset.replace("_", " ")
            weight = rounded(weights[asset])
            parts.append(f"{name} is {weight}% against a target of {targets[asset]}%")
            evidence += [
                Evidence(label=f"{name} weight", value=weight, unit="%"),
                Evidence(label=f"{name} target", value=targets[asset], unit="%"),
                Evidence(
                    label=f"{name} drift",
                    value=rounded(drifts[asset]),
                    unit="percentage points",
                    threshold=policy.maximum_drift_points,
                ),
            ]
        is_high = max(drifts.values()) > policy.high_drift_points
        return [
            self._finding(
                context,
                severity=Severity.HIGH if is_high else Severity.MEDIUM,
                title=f"Portfolio no longer matches a {context.profile.risk_profile} profile",
                detail=f"{'; '.join(parts).capitalize()}.",
                evidence=evidence,
            )
        ]


class LowCashDetector(AnomalyDetector):
    """Measures how many months of typical spending the cash balance covers."""

    check: ClassVar[CheckName] = CheckName.LOW_CASH

    def detect(self, context: AnalysisContext) -> list[Finding]:
        policy, cash = context.policy.low_cash, context.portfolio.cash_balance
        if cash is None:
            raise InsufficientDataError("the cash balance is missing")
        if cash < 0:
            return [self._describe(context, cash, None, Severity.HIGH)]
        months = MonthlySpending(context).totals
        if len(months) < policy.spending_months:
            raise InsufficientDataError(
                f"needs {policy.spending_months} complete months, found {len(months)}"
            )
        spending = median(months[-policy.spending_months :])
        if spending == 0 or cash / spending >= policy.minimum_months:
            return []
        is_high = cash / spending < policy.high_months
        severity = Severity.HIGH if is_high else Severity.MEDIUM
        return [self._describe(context, cash, spending, severity)]

    def _describe(
        self, context: AnalysisContext, cash: Decimal, spending: Decimal | None, severity: Severity
    ) -> Finding:
        currency = context.currency
        evidence = [Evidence(label="cash balance", value=cash, unit=currency)]
        if spending is None:
            detail = f"The cash balance is {cash:,} {currency}, so the account is overdrawn."
        else:
            covered = rounded(cash / spending)
            minimum = context.policy.low_cash.minimum_months
            detail = (
                f"Cash of {cash:,} {currency} covers {covered} months of typical spending; "
                f"the minimum is {minimum}."
            )
            evidence += [
                Evidence(label="monthly spending", value=rounded(spending), unit=currency),
                Evidence(label="months covered", value=covered, unit="months", threshold=minimum),
            ]
        return self._finding(
            context,
            severity=severity,
            title="Cash reserve is low",
            detail=detail,
            evidence=evidence,
        )
