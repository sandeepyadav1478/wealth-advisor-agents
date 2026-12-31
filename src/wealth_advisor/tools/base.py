"""Tool abstraction: agents send a typed request and get a typed response.

An agent knows the request and the response, never the class that does the work.
"""

import random
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any, ClassVar, Generic, TypeVar

from wealth_advisor.errors import ConfigurationError, TransientToolError
from wealth_advisor.observability import EventLogger

ResponseT = TypeVar("ResponseT")


class ToolRequest(Generic[ResponseT]):
    """Base for all requests. The type parameter is the response the tool returns."""

    __slots__ = ()


RequestT = TypeVar("RequestT", bound=ToolRequest[Any])


class Tool(ABC, Generic[RequestT, ResponseT]):
    name: ClassVar[str]
    request_type: ClassVar[type[ToolRequest[Any]]]

    @abstractmethod
    def execute(self, request: RequestT) -> ResponseT:
        """Do the work, raising TransientToolError only when a retry is safe and may help."""


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    """Exponential backoff with full jitter, so many workers do not retry in step.

    No attempt starts after the time budget is spent, so a slow service cannot stall a run.
    """

    max_attempts: int = 3
    budget_seconds: float = 20.0
    base_delay_seconds: float = 0.2
    max_delay_seconds: float = 5.0

    def allows_retry(self, attempt: int, elapsed_seconds: float) -> bool:
        return attempt < self.max_attempts and elapsed_seconds < self.budget_seconds

    def delay(self, attempt: int) -> float:
        ceiling = min(self.max_delay_seconds, self.base_delay_seconds * 2 ** (attempt - 1))
        return random.uniform(0, ceiling)  # noqa: S311 - jitter, not security


class ToolExecutor:
    """Finds the tool for a request and runs it with retries and logging."""

    def __init__(
        self,
        tools: Iterable[Tool[Any, Any]],
        retry_policy: RetryPolicy,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._tools: dict[type[ToolRequest[Any]], Tool[Any, Any]] = {}
        for tool in tools:
            if tool.request_type in self._tools:
                raise ConfigurationError(f"two tools handle {tool.request_type.__name__}")
            self._tools[tool.request_type] = tool
        self._retry_policy = retry_policy
        self._sleep = sleep
        self._log = EventLogger("tool_executor")

    def supports(self, request_type: type[ToolRequest[Any]]) -> bool:
        return request_type in self._tools

    def invoke(self, request: ToolRequest[ResponseT]) -> ResponseT:
        tool = self._tools.get(type(request))
        if tool is None:
            raise ConfigurationError(f"no tool handles {type(request).__name__}")
        attempt = 1
        first_started = time.perf_counter()
        while True:
            started = time.perf_counter()
            try:
                response: ResponseT = tool.execute(request)
            except Exception as error:
                will_retry = isinstance(
                    error, TransientToolError
                ) and self._retry_policy.allows_retry(attempt, time.perf_counter() - first_started)
                self._log.warning(
                    "tool_retrying" if will_retry else "tool_failed",
                    tool=tool.name,
                    attempt=attempt,
                    duration_ms=self._elapsed_ms(started),
                    error_type=type(error).__name__,
                )
                if not will_retry:
                    raise
            else:
                self._log.info(
                    "tool_succeeded",
                    tool=tool.name,
                    attempt=attempt,
                    duration_ms=self._elapsed_ms(started),
                )
                return response
            self._sleep(self._retry_policy.delay(attempt))
            attempt += 1

    @staticmethod
    def _elapsed_ms(started: float) -> float:
        return round((time.perf_counter() - started) * 1000, 2)
