"""Requests and responses exchanged between agents and tools."""

from collections.abc import Mapping
from dataclasses import dataclass

from wealth_advisor.models import (
    AnalysisResult,
    ClientPortfolio,
    CrmProfile,
    DataIssue,
    Finding,
    FindingHistory,
    Recommendation,
)
from wealth_advisor.tools.base import ToolRequest


@dataclass(frozen=True, slots=True)
class LoadedPortfolio:
    portfolio: ClientPortfolio
    issues: tuple[DataIssue, ...]


@dataclass(frozen=True, slots=True)
class LoadPortfolio(ToolRequest[LoadedPortfolio]):
    client_id: str


@dataclass(frozen=True, slots=True)
class FetchCrmProfile(ToolRequest[CrmProfile]):
    client_id: str


@dataclass(frozen=True, slots=True)
class DetectAnomalies(ToolRequest[AnalysisResult]):
    portfolio: ClientPortfolio
    profile: CrmProfile | None


@dataclass(frozen=True, slots=True)
class RecallFindings(ToolRequest[Mapping[str, FindingHistory]]):
    client_id: str
    fingerprints: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class DraftSummary(ToolRequest[str]):
    findings: tuple[Finding, ...]
    recommendations: tuple[Recommendation, ...]
