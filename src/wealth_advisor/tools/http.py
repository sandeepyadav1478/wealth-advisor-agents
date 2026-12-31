"""JSON over HTTP, with failures sorted into those worth retrying and those not."""

from collections.abc import Mapping
from typing import Any

import httpx

from wealth_advisor.errors import PermanentToolError, TransientToolError


class JsonHttpClient:
    _RETRYABLE_STATUS = frozenset({408, 425, 429, 500, 502, 503, 504})

    def __init__(self, service: str, http: httpx.Client) -> None:
        self._service = service
        self._http = http

    def request(self, method: str, path: str, *, json: Mapping[str, Any] | None = None) -> Any:
        try:
            response = self._http.request(method, path, json=json)
        except httpx.TimeoutException as error:
            raise TransientToolError(f"{self._service} timed out") from error
        except httpx.TransportError as error:
            raise TransientToolError(f"{self._service} is unreachable") from error
        except httpx.HTTPError as error:
            raise PermanentToolError(f"{self._service} request failed") from error
        if response.status_code in self._RETRYABLE_STATUS:
            raise TransientToolError(f"{self._service} returned HTTP {response.status_code}")
        if not response.is_success:
            raise PermanentToolError(f"{self._service} returned HTTP {response.status_code}")
        try:
            return response.json()
        except ValueError as error:
            raise PermanentToolError(f"{self._service} returned invalid JSON") from error

    def close(self) -> None:
        self._http.close()
