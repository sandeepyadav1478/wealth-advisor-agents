"""Exceptions raised across the application."""


class WealthAdvisorError(Exception):
    """Base class. Messages are safe to show: they never contain client data."""


class ConfigurationError(WealthAdvisorError):
    """Settings or policy are missing or invalid."""


class ToolError(WealthAdvisorError):
    """A tool could not complete its request."""


class TransientToolError(ToolError):
    """The failure may clear on its own, so the call can be retried."""


class PermanentToolError(ToolError):
    """Retrying cannot help."""


class InsufficientDataError(WealthAdvisorError):
    """A check cannot run on the data available."""


class UngroundedSummaryError(WealthAdvisorError):
    """A summary contains something the findings do not support."""


class StorageError(WealthAdvisorError):
    """Stored reports cannot be read or written."""


class RunNotFoundError(WealthAdvisorError):
    """No run exists with the given ID."""


class RunStateError(WealthAdvisorError):
    """The run is not in a state that allows the requested operation."""
