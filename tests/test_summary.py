import json

import pytest

from conftest import ROOT, FakeModel
from wealth_advisor.errors import UngroundedSummaryError
from wealth_advisor.models import ReportStatus, ReviewStatus, Severity, SummarySource
from wealth_advisor.tools.contracts import DraftSummary
from wealth_advisor.tools.summary import GroundingGuard

GROUNDED = "The client made an unusual payment of 85,000.00 USD, and cash covers 2.22 months."


def run_with(open_app, llm_settings, model, client_id="C002"):
    application = open_app(settings=llm_settings, llm_transport=model.transport)
    return application.orchestrator.run(client_id)


def test_uses_a_summary_whose_figures_all_come_from_the_findings(open_app, llm_settings):
    report = run_with(open_app, llm_settings, FakeModel(GROUNDED))
    assert report.summary.source is SummarySource.MODEL
    assert report.summary.text == GROUNDED


@pytest.mark.parametrize(
    "answer",
    [
        "The client could lose 12% of the portfolio.",
        "Cash covers about 2.2 months.",
        "",
        "x" * 1501,
    ],
    ids=["invented", "rounded", "empty", "too long"],
)
def test_falls_back_when_the_summary_cannot_be_trusted(open_app, llm_settings, answer):
    report = run_with(open_app, llm_settings, FakeModel(answer))
    assert report.summary.source is SummarySource.TEMPLATE
    assert report.summary.fallback_reason
    assert report.status is ReportStatus.COMPLETE


def test_the_model_never_sees_or_uses_a_statistical_score(open_app, llm_settings):
    model = FakeModel("The payment is 66.95 standard deviations above normal.")
    report = run_with(open_app, llm_settings, model)
    assert "66.95" in report.model_dump_json()
    assert "66.95" not in model.prompts
    assert report.summary.source is SummarySource.TEMPLATE


@pytest.mark.parametrize(
    ("answer", "review"),
    [
        ("Cash covers 1.90 months.", ReviewStatus.PENDING),
        ("Cash covers 9 months.", ReviewStatus.NOT_REQUIRED),
    ],
    ids=["model summary", "template summary"],
)
def test_a_model_summary_is_never_released_unread(open_app, llm_settings, tmp_path, answer, review):
    client = json.loads((ROOT / "data/clients/C001.json").read_text())
    client["cash_balance"] = "10000.00"
    (tmp_path / "C001.json").write_text(json.dumps(client))
    settings = llm_settings.model_copy(update={"clients_dir": tmp_path})
    report = run_with(open_app, settings, FakeModel(answer), client_id="C001")
    assert [finding.severity for finding in report.findings] == [Severity.MEDIUM]
    assert report.review.status is review


def test_falls_back_when_the_model_is_down(open_app, llm_settings):
    model = FakeModel("", status=503)
    report = run_with(open_app, llm_settings, model)
    assert report.summary.source is SummarySource.TEMPLATE
    assert len(model.requests) == 3


def test_the_prompt_identifies_no_one(open_app, llm_settings):
    model = FakeModel(GROUNDED)
    report = run_with(open_app, llm_settings, model)
    assert "85,000.00" in model.prompts
    private = ["C002", "Overseas account holder", "Building contractor", "RM-104", "2026-12-18"]
    private += [item for finding in report.findings for item in finding.transaction_ids]
    assert [item for item in private if item in model.prompts] == []


def test_the_model_is_not_called_without_findings(open_app, llm_settings):
    model = FakeModel(GROUNDED)
    run_with(open_app, llm_settings, model, client_id="C001")
    assert model.requests == []


def test_the_guard_reads_figures_in_any_common_format():
    guard, request = GroundingGuard(), DraftSummary((), ())
    for text in ("$1,000", "5%", "1.5x", "in 2026"):
        with pytest.raises(UngroundedSummaryError):
            guard.verify(text, request)


def test_an_unexpected_reply_is_handled(open_app, llm_settings):
    model = FakeModel(None)
    assert run_with(open_app, llm_settings, model).summary.source is SummarySource.TEMPLATE
    assert json.loads(model.requests[0].content)["model"] == "test-model"
