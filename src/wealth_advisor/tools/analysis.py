"""Exposes the anomaly engine as a tool."""

from typing import ClassVar

from wealth_advisor.analysis.engine import AnomalyEngine
from wealth_advisor.models import AnalysisResult
from wealth_advisor.tools.base import Tool
from wealth_advisor.tools.contracts import DetectAnomalies


class DetectAnomaliesTool(Tool[DetectAnomalies, AnalysisResult]):
    name: ClassVar[str] = "detect_anomalies"
    request_type: ClassVar = DetectAnomalies

    def __init__(self, engine: AnomalyEngine) -> None:
        self._engine = engine

    def execute(self, request: DetectAnomalies) -> AnalysisResult:
        return self._engine.analyze(request.portfolio, request.profile)
