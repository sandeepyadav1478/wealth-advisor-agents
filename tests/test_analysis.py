from decimal import Decimal

import pytest

from wealth_advisor.analysis.base import AnalysisContext, AnomalyDetector, RobustBaseline
from wealth_advisor.analysis.engine import AnomalyEngine
from wealth_advisor.analysis.portfolio import (
    AllocationDriftDetector,
    LowCashDetector,
    SpendingTrendDetector,
)
from wealth_advisor.analysis.transactions import DuplicatePaymentDetector, UnusualAmountDetector
from wealth_advisor.errors import InsufficientDataError
from wealth_advisor.models import AssetClass, CheckName, CheckStatus, Severity


@pytest.fixture
def detect(policy, profile):
    def _detect(detector: AnomalyDetector, builder, crm=profile):
        return detector.detect(AnalysisContext(builder.build(), crm, policy))

    return _detect


def values(finding) -> dict[str, Decimal]:
    return {item.label: item.value for item in finding.evidence}


class TestRobustBaseline:
    def test_scores_with_the_median_deviation(self):
        baseline = RobustBaseline([Decimal(n) for n in (10, 12, 14, 16, 100)])
        # median 14, deviations 4 2 0 2 86, median deviation 2: 86 / (2 * 1.482602)
        assert round(baseline.score(Decimal(100)), 3) == Decimal("29.003")

    def test_uses_the_mean_deviation_when_most_amounts_are_equal(self):
        baseline = RobustBaseline([Decimal(10)] * 9 + [Decimal(110)])
        # mean deviation 10: 100 / (10 * 1.253314)
        assert round(baseline.score(Decimal(110)), 3) == Decimal("7.979")

    def test_equal_amounts_are_never_unusual(self):
        assert RobustBaseline([Decimal(10)] * 6).score(Decimal(10)) == 0


class TestUnusualAmount:
    def test_flags_a_large_payment_in_a_category_with_history(self, detect, portfolio):
        portfolio.pay_monthly("1000").pay(12, 20, "9000")
        [finding] = detect(UnusualAmountDetector(), portfolio)
        assert finding.transaction_ids == ("T13",)
        assert values(finding)["median amount"] == 1000

    def test_a_first_payment_in_a_new_category_is_compared_with_all_payments(
        self, detect, portfolio
    ):
        portfolio.pay_monthly("1000").pay(12, 20, "60000", category="transfer")
        [finding] = detect(UnusualAmountDetector(), portfolio)
        assert finding.severity is Severity.HIGH
        assert "13 debit transactions" in finding.detail

    def test_ignores_payments_below_the_minimum_amount(self, detect, portfolio):
        portfolio.pay_monthly("100").pay(12, 20, "4999.99")
        assert detect(UnusualAmountDetector(), portfolio) == []

    def test_ignores_a_small_rise_in_a_large_fixed_payment(self, detect, portfolio):
        portfolio.pay_monthly("6000").pay(12, 20, "6050")
        assert detect(UnusualAmountDetector(), portfolio) == []

    def test_ignores_payments_before_the_review_window(self, detect, portfolio):
        portfolio.pay_monthly("1000").pay(3, 20, "9000")
        assert detect(UnusualAmountDetector(), portfolio) == []

    def test_flags_a_large_deposit(self, detect, portfolio):
        portfolio.pay_monthly("1000")
        for month in range(1, 13):
            portfolio.receive(month, 1, "5000")
        portfolio.receive(12, 15, "40000", category="other")
        [finding] = detect(UnusualAmountDetector(), portfolio)
        assert finding.title == "Unusually large deposit"

    @pytest.mark.parametrize(
        ("cash", "severity"), [("1000000", Severity.MEDIUM), ("100000", Severity.HIGH)]
    )
    def test_severity_depends_on_the_share_of_wealth(self, detect, portfolio, cash, severity):
        portfolio.cash = Decimal(cash)
        portfolio.pay_monthly("1000").pay(12, 20, "9000")
        assert detect(UnusualAmountDetector(), portfolio)[0].severity is severity

    def test_unknown_wealth_raises_the_severity(self, detect, portfolio):
        portfolio.cash = None
        portfolio.pay_monthly("1000").pay(12, 20, "9000")
        assert detect(UnusualAmountDetector(), portfolio)[0].severity is Severity.HIGH

    def test_needs_history(self, detect, portfolio):
        with pytest.raises(InsufficientDataError):
            detect(UnusualAmountDetector(), portfolio.pay(12, 1, "9000"))


class TestDuplicatePayment:
    def test_groups_every_matching_payment(self, detect, portfolio):
        for day in (10, 12, 15):
            portfolio.pay(12, day, "500", to="Builder" if day != 12 else "BUILDER")
        [finding] = detect(DuplicatePaymentDetector(), portfolio)
        assert finding.transaction_ids == ("T1", "T2", "T3")
        assert values(finding)["possible overpayment"] == 1000

    @pytest.mark.parametrize(
        ("day", "amount", "to"),
        [(14, "500", "Builder"), (11, "500.01", "Builder"), (11, "500", "Plumber")],
        ids=["outside the window", "different amount", "different counterparty"],
    )
    def test_ignores_payments_that_do_not_match(self, detect, portfolio, day, amount, to):
        portfolio.pay(12, 10, "500", to="Builder").pay(12, day, amount, to=to)
        assert detect(DuplicatePaymentDetector(), portfolio) == []

    def test_a_deposit_is_not_a_duplicate_payment(self, detect, portfolio):
        portfolio.pay(12, 10, "500", to="Builder").receive(12, 11, "500", source="Builder")
        assert detect(DuplicatePaymentDetector(), portfolio) == []


class TestSpendingTrend:
    def test_flags_a_sustained_rise(self, detect, portfolio):
        portfolio.pay_monthly("1000", range(1, 10)).pay_monthly("1500", range(10, 13))
        [finding] = detect(SpendingTrendDetector(), portfolio)
        assert values(finding)["increase in monthly spending"] == 50

    def test_a_rise_at_the_limit_is_accepted(self, detect, portfolio):
        portfolio.pay_monthly("1000", range(1, 10)).pay_monthly("1250", range(10, 13))
        assert detect(SpendingTrendDetector(), portfolio) == []

    def test_one_large_payment_is_not_a_trend(self, detect, portfolio):
        portfolio.pay_monthly("1000").pay(12, 20, "90000")
        assert detect(SpendingTrendDetector(), portfolio) == []

    def test_investments_are_not_spending(self, detect, portfolio):
        portfolio.pay_monthly("1000").pay_monthly("9000", range(10, 13), category="investment")
        assert detect(SpendingTrendDetector(), portfolio) == []

    def test_an_incomplete_last_month_is_left_out(self, detect, portfolio):
        portfolio.end = portfolio.end.replace(day=30)
        portfolio.pay_monthly("1000", range(1, 12))
        assert detect(SpendingTrendDetector(), portfolio) == []

    def test_needs_six_complete_months(self, detect, portfolio):
        portfolio.start = portfolio.start.replace(month=7, day=2)
        with pytest.raises(InsufficientDataError, match="found 5"):
            detect(SpendingTrendDetector(), portfolio.pay_monthly("1000", range(8, 13)))


class TestAllocationDrift:
    def test_a_portfolio_on_target_passes(self, detect, portfolio):
        portfolio.hold(AssetClass.EQUITY, "500000").hold(AssetClass.FIXED_INCOME, "350000")
        portfolio.hold(AssetClass.ALTERNATIVES, "50000")
        assert detect(AllocationDriftDetector(), portfolio) == []

    def test_drift_at_the_limit_is_accepted(self, detect, portfolio):
        portfolio.hold(AssetClass.EQUITY, "600000").hold(AssetClass.FIXED_INCOME, "250000")
        portfolio.hold(AssetClass.ALTERNATIVES, "50000")
        assert detect(AllocationDriftDetector(), portfolio) == []

    def test_reports_only_the_classes_that_drifted(self, detect, portfolio):
        portfolio.hold(AssetClass.EQUITY, "650000").hold(AssetClass.FIXED_INCOME, "200000")
        portfolio.hold(AssetClass.ALTERNATIVES, "50000")
        [finding] = detect(AllocationDriftDetector(), portfolio)
        assert finding.severity is Severity.MEDIUM
        assert values(finding) == {
            "equity weight": 65,
            "equity target": 50,
            "equity drift": 15,
            "fixed income weight": 20,
            "fixed income target": 35,
            "fixed income drift": 15,
        }

    def test_needs_the_crm_profile(self, detect, portfolio):
        with pytest.raises(InsufficientDataError, match="risk profile"):
            detect(AllocationDriftDetector(), portfolio, crm=None)

    def test_needs_a_positive_portfolio(self, detect, portfolio):
        portfolio.cash = Decimal(0)
        with pytest.raises(InsufficientDataError, match="no positive value"):
            detect(AllocationDriftDetector(), portfolio)


class TestLowCash:
    @pytest.mark.parametrize(
        ("cash", "severity"),
        [("3000", None), ("2999", Severity.MEDIUM), ("999", Severity.HIGH), ("-1", Severity.HIGH)],
    )
    def test_severity_follows_the_months_covered(self, detect, portfolio, cash, severity):
        portfolio.cash = Decimal(cash)
        findings = detect(LowCashDetector(), portfolio.pay_monthly("1000"))
        assert [finding.severity for finding in findings] == ([severity] if severity else [])

    def test_no_spending_needs_no_reserve(self, detect, portfolio):
        portfolio.cash = Decimal(0)
        assert detect(LowCashDetector(), portfolio) == []

    def test_needs_a_cash_balance(self, detect, portfolio):
        portfolio.cash = None
        with pytest.raises(InsufficientDataError):
            detect(LowCashDetector(), portfolio)


class TestEngine:
    def test_a_broken_check_does_not_stop_the_others(self, policy, profile, portfolio):
        class BrokenDetector(AnomalyDetector):
            check = CheckName.SPENDING_TREND

            def detect(self, context):
                raise ZeroDivisionError

        portfolio.cash = Decimal("10")
        engine = AnomalyEngine([BrokenDetector(), LowCashDetector()], policy)
        result = engine.analyze(portfolio.pay_monthly("1000").build(), profile)
        assert [check.status for check in result.checks] == [
            CheckStatus.FAILED,
            CheckStatus.COMPLETED,
        ]
        assert len(result.findings) == 1

    def test_every_standard_check_runs(self, policy, profile, portfolio):
        result = AnomalyEngine.with_standard_checks(policy).analyze(portfolio.build(), profile)
        assert {check.check for check in result.checks} == set(CheckName)

    def test_a_fingerprint_is_stable_and_specific_to_the_client(self, policy, profile, portfolio):
        portfolio.cash = Decimal("10")
        engine = AnomalyEngine([LowCashDetector()], policy)
        built = portfolio.pay_monthly("1000").build()
        other = built.model_copy(update={"client_id": "C200"})
        first, again, different = (
            engine.analyze(item, profile).findings[0].fingerprint for item in (built, built, other)
        )
        assert first == again != different
