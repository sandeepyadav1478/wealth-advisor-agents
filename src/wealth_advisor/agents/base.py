"""Common behaviour for every agent."""

import time
from abc import ABC, abstractmethod
from typing import ClassVar

from wealth_advisor.errors import WealthAdvisorError
from wealth_advisor.models import Failure
from wealth_advisor.observability import EventLogger
from wealth_advisor.state import RunState, StateUpdate
from wealth_advisor.tools.base import ToolExecutor


class Agent(ABC):
    """Stateless: takes the run state and returns only what it changed.

    An error becomes a recorded failure, so the orchestrator always gets control back.
    """

    name: ClassVar[str]

    def __init__(self, tools: ToolExecutor) -> None:
        self._tools = tools
        self._log = EventLogger(self.name)

    @abstractmethod
    def handle(self, state: RunState) -> StateUpdate:
        """Do this agent's job."""

    def __call__(self, state: RunState) -> StateUpdate:
        self._log.info("agent_started")
        started = time.perf_counter()
        try:
            update = self.handle(state)
        except WealthAdvisorError as error:
            self._log.error("agent_failed", error=str(error))
            return {"failure": Failure(stage=self.name, message=str(error))}
        except Exception:  # noqa: BLE001 - a bug must end in a failed report, not a crash
            self._log.error("agent_crashed", exc_info=True)
            return {"failure": Failure(stage=self.name, message="internal error, see the log")}
        duration_ms = round((time.perf_counter() - started) * 1000, 2)
        self._log.info("agent_finished", duration_ms=duration_ms)
        return update
