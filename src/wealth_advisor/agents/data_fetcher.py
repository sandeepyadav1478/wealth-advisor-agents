"""Collects the client's financial data and CRM context."""

from typing import ClassVar

from wealth_advisor.agents.base import Agent
from wealth_advisor.errors import ToolError
from wealth_advisor.models import CrmProfile, DataIssue
from wealth_advisor.state import RunState, StateUpdate
from wealth_advisor.tools.contracts import FetchCrmProfile, LoadPortfolio


class DataFetcherAgent(Agent):
    """Financial data is essential. CRM context is not, so losing it only narrows the report."""

    name: ClassVar[str] = "data_fetcher"

    def handle(self, state: RunState) -> StateUpdate:
        client_id = state["client_id"]
        loaded = self._tools.invoke(LoadPortfolio(client_id))
        issues = list(loaded.issues)
        profile: CrmProfile | None = None
        try:
            profile = self._tools.invoke(FetchCrmProfile(client_id))
        except ToolError as error:
            self._log.warning("continuing_without_crm", reason=str(error))
            issues.append(DataIssue(source="crm", message=str(error)))
        if loaded.issues:
            self._log.warning(
                "data_issues_found", reason=f"{len(loaded.issues)} problems in the client data"
            )
        return {"portfolio": loaded.portfolio, "profile": profile, "issues": issues}
