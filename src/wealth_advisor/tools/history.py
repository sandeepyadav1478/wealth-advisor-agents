"""Exposes long-term memory as a tool."""

from collections.abc import Mapping
from typing import ClassVar

from wealth_advisor.errors import StorageError, TransientToolError
from wealth_advisor.memory import InsightStore
from wealth_advisor.models import FindingHistory
from wealth_advisor.tools.base import Tool
from wealth_advisor.tools.contracts import RecallFindings


class RecallFindingsTool(Tool[RecallFindings, Mapping[str, FindingHistory]]):
    name: ClassVar[str] = "recall_findings"
    request_type: ClassVar = RecallFindings

    def __init__(self, store: InsightStore) -> None:
        self._store = store

    def execute(self, request: RecallFindings) -> Mapping[str, FindingHistory]:
        try:
            return self._store.recall(request.client_id, request.fingerprints)
        except StorageError as error:
            raise TransientToolError(str(error)) from error
