"""Runs every check and isolates their failures from each other."""

from collections.abc import Sequence

from wealth_advisor.analysis.base import AnalysisContext, AnomalyDetector
from wealth_advisor.analysis.portfolio import (
    AllocationDriftDetector,
    LowCashDetector,
    SpendingTrendDetector,
)
from wealth_advisor.analysis.transactions import DuplicatePaymentDetector, UnusualAmountDetector
from wealth_advisor.config import AnalysisPolicy
from wealth_advisor.errors import InsufficientDataError
from wealth_advisor.models import (
    AnalysisResult,
    CheckOutcome,
    CheckStatus,
    ClientPortfolio,
    CrmProfile,
    Finding,
    Severity,
)
from wealth_advisor.observability import EventLogger


class AnomalyEngine:
    def __init__(self, detectors: Sequence[AnomalyDetector], policy: AnalysisPolicy) -> None:
        self._detectors = detectors
        self._policy = policy
        self._log = EventLogger("anomaly_engine")

    @classmethod
    def with_standard_checks(cls, policy: AnalysisPolicy) -> "AnomalyEngine":
        detectors = (
            UnusualAmountDetector(),
            DuplicatePaymentDetector(),
            SpendingTrendDetector(),
            AllocationDriftDetector(),
            LowCashDetector(),
        )
        return cls(detectors, policy)

    def analyze(self, portfolio: ClientPortfolio, profile: CrmProfile | None) -> AnalysisResult:
        context = AnalysisContext(portfolio=portfolio, profile=profile, policy=self._policy)
        findings: list[Finding] = []
        outcomes: list[CheckOutcome] = []
        for detector in self._detectors:
            outcome, found = self._run(detector, context)
            outcomes.append(outcome)
            findings.extend(found)
        findings.sort(key=lambda finding: finding.severity is not Severity.HIGH)
        return AnalysisResult(checks=tuple(outcomes), findings=tuple(findings))

    def _run(
        self, detector: AnomalyDetector, context: AnalysisContext
    ) -> tuple[CheckOutcome, list[Finding]]:
        check = detector.check
        try:
            findings = detector.detect(context)
        except InsufficientDataError as error:
            self._log.warning("check_skipped", check=check, reason=str(error))
            return CheckOutcome(check=check, status=CheckStatus.SKIPPED, reason=str(error)), []
        except Exception:  # noqa: BLE001 - one broken check must not hide the others
            self._log.error("check_failed", check=check, exc_info=True)
            reason = "the check stopped on an internal error"
            return CheckOutcome(check=check, status=CheckStatus.FAILED, reason=reason), []
        self._log.info("check_completed", check=check, findings=len(findings))
        return CheckOutcome(check=check, status=CheckStatus.COMPLETED), findings
