"""CRM access. The client speaks real HTTP; only the server is simulated."""

import json
from pathlib import Path
from typing import ClassVar

import httpx
from pydantic import ValidationError

from wealth_advisor.errors import ConfigurationError, PermanentToolError
from wealth_advisor.models import CrmProfile
from wealth_advisor.tools.base import Tool
from wealth_advisor.tools.contracts import FetchCrmProfile
from wealth_advisor.tools.http import JsonHttpClient


class SimulatedCrmTransport(httpx.MockTransport):
    """Answers CRM requests from a file of status codes and bodies, one per client."""

    def __init__(self, responses_path: Path) -> None:
        try:
            self._responses = json.loads(responses_path.read_text("utf-8"))
        except (OSError, ValueError) as error:
            raise ConfigurationError(f"cannot read CRM responses {responses_path}") from error
        super().__init__(self._respond)

    def _respond(self, request: httpx.Request) -> httpx.Response:
        client_id = request.url.path.rsplit("/", 1)[-1]
        reply = self._responses.get(client_id, {"status": 404})
        return httpx.Response(reply["status"], json=reply.get("body"))


class FetchCrmProfileTool(Tool[FetchCrmProfile, CrmProfile]):
    name: ClassVar[str] = "fetch_crm_profile"
    request_type: ClassVar = FetchCrmProfile

    def __init__(self, crm: JsonHttpClient) -> None:
        self._crm = crm

    def execute(self, request: FetchCrmProfile) -> CrmProfile:
        try:
            profile = CrmProfile.model_validate(
                self._crm.request("GET", f"/clients/{request.client_id}")
            )
        except ValidationError as error:
            raise PermanentToolError("the CRM returned an invalid profile") from error
        if profile.client_id != request.client_id:
            raise PermanentToolError("the CRM returned a different client's profile")
        return profile
