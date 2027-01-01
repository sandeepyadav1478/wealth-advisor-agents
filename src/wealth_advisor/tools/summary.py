"""Model-written summaries, and the guard that decides whether to trust one."""

import re
from decimal import Decimal
from typing import ClassVar

from wealth_advisor.errors import PermanentToolError, UngroundedSummaryError
from wealth_advisor.models import SCORE
from wealth_advisor.tools.base import Tool
from wealth_advisor.tools.contracts import DraftSummary
from wealth_advisor.tools.http import JsonHttpClient


class ModelBrief:
    """The facts a model may see: no client ID, counterparty, transaction ID or raw score."""

    def __init__(self, request: DraftSummary) -> None:
        actions = {item.finding: item.action for item in request.recommendations}
        self.figures: set[Decimal] = set()
        lines: list[str] = []
        for finding in request.findings:
            lines.append(f"Finding ({finding.severity}): {finding.title}")
            for item in finding.evidence:
                if item.unit != SCORE:
                    lines.append(f"- {item.label}: {item.value:,} {item.unit}")
                    self.figures.add(item.value)
            lines.append(f"- recommended action: {actions[finding.fingerprint]}")
        self.text = "\n".join(lines)


class DraftSummaryTool(Tool[DraftSummary, str]):
    """Asks an OpenAI-compatible model to word facts that code has already established."""

    name: ClassVar[str] = "draft_summary"
    request_type: ClassVar = DraftSummary

    _INSTRUCTIONS = (
        "You write short briefings for a wealth advisor. Use only the facts given. "
        "Write one paragraph of plain text, at most 120 words, most serious finding first. "
        "Cover every finding, with only its one or two most important figures. "
        "Copy every figure exactly as written. Do not calculate, round, estimate or add figures, "
        "dates, causes or advice. Call the person 'the client'."
    )

    def __init__(self, llm: JsonHttpClient, model: str) -> None:
        self._llm = llm
        self._model = model

    def execute(self, request: DraftSummary) -> str:
        reply = self._llm.request(
            "POST",
            "chat/completions",
            json={
                "model": self._model,
                "messages": [
                    {"role": "system", "content": self._INSTRUCTIONS},
                    {"role": "user", "content": ModelBrief(request).text},
                ],
            },
        )
        try:
            text = reply["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as error:
            raise PermanentToolError("the model returned an unexpected response") from error
        if not isinstance(text, str):
            raise PermanentToolError("the model returned no text")
        return text.strip()


class GroundingGuard:
    """Rejects a summary that is empty, too long, or has a figure the findings do not contain.

    It checks figures, not claims, which is why a person must review any model-written summary.
    """

    _NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")
    _MAX_CHARACTERS = 1500

    def verify(self, text: str, request: DraftSummary) -> None:
        if not text:
            raise UngroundedSummaryError("the model returned an empty summary")
        if len(text) > self._MAX_CHARACTERS:
            raise UngroundedSummaryError("the model's summary is too long")
        used = {Decimal(match.replace(",", "")) for match in self._NUMBER.findall(text)}
        if used - ModelBrief(request).figures:
            raise UngroundedSummaryError("the model used a figure that is not in the findings")
