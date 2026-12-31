"""Finds anomalies and compares them with the client's past reports."""

from typing import ClassVar

from wealth_advisor.agents.base import Agent
from wealth_advisor.errors import ToolError
from wealth_advisor.models import DataIssue
from wealth_advisor.state import RunState, StateUpdate
from wealth_advisor.tools.contracts import DetectAnomalies, RecallFindings


class AnalyzerAgent(Agent):
    name: ClassVar[str] = "analyzer"

    def handle(self, state: RunState) -> StateUpdate:
        analysis = self._tools.invoke(DetectAnomalies(state["portfolio"], state["profile"]))
        if not analysis.findings:
            return {"analysis": analysis}
        fingerprints = tuple(finding.fingerprint for finding in analysis.findings)
        try:
            history = self._tools.invoke(RecallFindings(state["client_id"], fingerprints))
        except ToolError as error:
            self._log.warning("continuing_without_history", reason=str(error))
            issue = DataIssue(source="history", message=str(error))
            return {"analysis": analysis, "issues": [issue]}
        findings = tuple(
            finding.model_copy(update={"history": history[finding.fingerprint]})
            for finding in analysis.findings
        )
        return {"analysis": analysis.model_copy(update={"findings": findings})}
