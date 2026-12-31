"""Structured logging: one JSON object per event, tied together by run ID."""

import json
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT_LOGGER = "wealth_advisor"


class RunContext:
    """Carries the identifiers that every log line in a run must include."""

    _fields: ContextVar[dict[str, str] | None] = ContextVar("run_context", default=None)

    @classmethod
    @contextmanager
    def bind(cls, **fields: str) -> Iterator[None]:
        token = cls._fields.set({**cls.current(), **fields})
        try:
            yield
        finally:
            cls._fields.reset(token)

    @classmethod
    def current(cls) -> dict[str, str]:
        return cls._fields.get() or {}


class EventLogger:
    """Logs named events. Pass identifiers and counts, never names or amounts."""

    def __init__(self, component: str) -> None:
        self._component = component
        self._logger = logging.getLogger(f"{ROOT_LOGGER}.{component}")

    def info(self, event: str, **fields: Any) -> None:
        self._log(logging.INFO, event, fields)

    def warning(self, event: str, **fields: Any) -> None:
        self._log(logging.WARNING, event, fields)

    def error(self, event: str, *, exc_info: bool = False, **fields: Any) -> None:
        self._log(logging.ERROR, event, fields, exc_info=exc_info)

    def _log(
        self, level: int, event: str, fields: dict[str, Any], *, exc_info: bool = False
    ) -> None:
        context = {"component": self._component, **RunContext.current(), **fields}
        self._logger.log(level, event, extra={"event_fields": context}, exc_info=exc_info)


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        entry: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "level": record.levelname,
            "event": record.getMessage(),
            **getattr(record, "event_fields", {}),
        }
        if record.exc_info:
            entry["traceback"] = self.formatException(record.exc_info)
        return json.dumps(entry, default=str)


class ConsoleFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        fields = getattr(record, "event_fields", {})
        shown = [fields[name] for name in ("tool", "check", "reason", "error") if name in fields]
        return f"{record.levelname}: {' - '.join([record.getMessage(), *map(str, shown)])}"


class LogSetup:
    """Sends every event to a JSON file and only warnings to the terminal."""

    @staticmethod
    def configure(log_path: Path) -> None:
        to_file = logging.FileHandler(log_path, encoding="utf-8")
        to_file.setFormatter(JsonFormatter())
        to_console = logging.StreamHandler()
        to_console.setLevel(logging.WARNING)
        to_console.setFormatter(ConsoleFormatter())
        logger = logging.getLogger(ROOT_LOGGER)
        logger.setLevel(logging.INFO)
        logger.propagate = False
        logger.handlers = [to_file, to_console]
