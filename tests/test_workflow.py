import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import httpx
import pytest
from langsmith.utils import get_env_var, tracing_is_enabled

from conftest import NOW, decide
from wealth_advisor.agents.analyzer import AnalyzerAgent
from wealth_advisor.errors import RunNotFoundError, RunStateError, StorageError
from wealth_advisor.memory import SqliteInsightStore
from wealth_advisor.models import (
    CheckName,
    CheckStatus,
    ReportStatus,
    ReviewAction,
    ReviewStatus,
    SummarySource,
)
from wealth_advisor.observability import LogSetup


@pytest.fixture
def orchestrator(open_app):
    return open_app().orchestrator


def query_history(settings, statement: str) -> list[tuple]:
    with closing(sqlite3.connect(settings.state_dir / "insights.db")) as connection, connection:
        return connection.execute(statement).fetchall()


def stored_reports(settings) -> list[tuple[str, int]]:
    return query_history(settings, "SELECT run_id, released FROM reports")


class TestReports:
    def test_a_healthy_client_is_released_without_review(self, orchestrator, settings):
        report = orchestrator.run("C001")
        assert report.status is ReportStatus.COMPLETE
        assert report.review.status is ReviewStatus.NOT_REQUIRED
        assert (report.released, report.findings) == (True, ())
        assert stored_reports(settings) == [(report.run_id, 1)]

    def test_a_risky_client_is_held_with_every_finding(self, orchestrator, settings):
        report = orchestrator.run("C002")
        assert {finding.check for finding in report.findings} == set(CheckName)
        assert len(report.recommendations) == len(report.findings)
        assert report.review.status is ReviewStatus.PENDING
        assert not report.released
        assert stored_reports(settings) == []

    def test_a_crm_outage_narrows_the_report_and_requires_review(self, orchestrator):
        report = orchestrator.run("C003")
        assert report.status is ReportStatus.PARTIAL
        assert report.review.status is ReviewStatus.PENDING
        skipped = [item.check for item in report.checks if item.status is CheckStatus.SKIPPED]
        assert skipped == [CheckName.ALLOCATION_DRIFT]
        assert "allocation drift check did not run" in report.summary.text

    def test_a_short_crm_outage_is_invisible(self, open_app):
        answers = [
            httpx.Response(503),
            httpx.Response(
                200,
                json={
                    "client_id": "C001",
                    "risk_profile": "balanced",
                    "relationship_manager": "RM-1",
                },
            ),
        ]
        crm = httpx.MockTransport(lambda _: answers.pop(0))
        report = open_app(crm_transport=crm).orchestrator.run("C001")
        assert report.status is ReportStatus.COMPLETE

    def test_bad_records_are_listed(self, orchestrator):
        report = orchestrator.run("C004")
        assert report.status is ReportStatus.PARTIAL
        assert len(report.issues) == 9
        assert "8 invalid records were left out" in report.summary.text

    def test_an_unknown_client_fails_cleanly(self, orchestrator):
        report = orchestrator.run("C999")
        assert report.status is ReportStatus.FAILED
        assert report.failure.stage == "data_fetcher"
        assert not report.released

    def test_a_bug_in_an_agent_ends_in_a_failed_report(self, orchestrator, monkeypatch):
        def crash(self, state):
            raise KeyError("private detail")

        monkeypatch.setattr(AnalyzerAgent, "handle", crash)
        report = orchestrator.run("C001")
        assert report.status is ReportStatus.FAILED
        assert "private detail" not in report.model_dump_json()


class TestReview:
    def test_approval_releases_the_report(self, orchestrator, settings):
        run_id = orchestrator.run("C002").run_id
        report = orchestrator.review(run_id, decide(ReviewAction.APPROVE))
        assert (report.review.status, report.released) == (ReviewStatus.APPROVED, True)
        assert report.review.decision.decided_at == NOW
        assert stored_reports(settings) == [(run_id, 1)]

    def test_rejection_is_recorded_but_not_released(self, orchestrator, settings):
        run_id = orchestrator.run("C002").run_id
        report = orchestrator.review(run_id, decide(ReviewAction.REJECT, comment="Known transfer"))
        assert (report.review.status, report.released) == (ReviewStatus.REJECTED, False)
        assert stored_reports(settings) == [(run_id, 0)]

    def test_an_edit_keeps_the_original_summary(self, orchestrator):
        draft = orchestrator.run("C002")
        report = orchestrator.review(
            draft.run_id, decide(ReviewAction.EDIT, revised_summary="Call the client today.")
        )
        assert report.summary.text == "Call the client today."
        assert report.summary.source is SummarySource.REVIEWER
        assert report.superseded_summary == draft.summary
        assert report.released

    def test_a_decision_must_be_explained(self):
        with pytest.raises(ValueError, match="comment"):
            decide(ReviewAction.REJECT)
        with pytest.raises(ValueError, match="revised summary"):
            decide(ReviewAction.EDIT)
        with pytest.raises(ValueError, match="revised summary"):
            decide(ReviewAction.APPROVE, revised_summary="Changed while approving")

    def test_a_waiting_run_survives_a_restart(self, open_app):
        first = open_app()
        waiting = first.orchestrator.run("C002")
        first.close()
        report = open_app().orchestrator.review(waiting.run_id, decide(ReviewAction.APPROVE))
        assert report.released
        assert report.findings == waiting.findings

    def test_a_run_is_decided_once(self, orchestrator):
        run_id = orchestrator.run("C002").run_id
        orchestrator.review(run_id, decide(ReviewAction.APPROVE))
        with pytest.raises(RunStateError, match="already finished"):
            orchestrator.review(run_id, decide(ReviewAction.REJECT, comment="Too late"))

    def test_reviewers_who_decide_together_cannot_both_win(self, open_app, settings):
        run_id = open_app().orchestrator.run("C002").run_id
        decisions = [decide(ReviewAction.APPROVE), decide(ReviewAction.REJECT, comment="No")]

        def submit(decision):
            try:
                report = open_app().orchestrator.review(run_id, decision)
            except RunStateError:
                return None
            assert report.review.decision == decision
            return report

        with ThreadPoolExecutor(2) as pool:
            accepted = [report for report in pool.map(submit, decisions) if report]
        assert len(accepted) == 1
        assert accepted[0].review.decision in decisions
        assert stored_reports(settings) == [(run_id, int(accepted[0].released))]

    def test_a_reviewer_is_told_when_someone_else_decided_first(self, open_app, monkeypatch):
        slow, fast = open_app().orchestrator, open_app().orchestrator
        run_id = slow.run("C002").run_id
        load = slow._load

        def decided_in_between(requested_id):
            snapshot = load(requested_id)
            fast.review(run_id, decide(ReviewAction.APPROVE))
            return snapshot

        monkeypatch.setattr(slow, "_load", decided_in_between)
        with pytest.raises(RunStateError, match="another reviewer"):
            slow.review(run_id, decide(ReviewAction.REJECT, comment="No"))

    def test_losing_a_race_to_another_reviewer_leaves_the_run_finished(self, open_app, monkeypatch):
        orchestrator = open_app().orchestrator
        run_id = orchestrator.run("C002").run_id
        record = SqliteInsightStore.record

        def record_after_someone_else(self, report):
            other = report.review.model_copy(update={"decision": decide(ReviewAction.APPROVE)})
            record(self, report.model_copy(update={"review": other}))
            return record(self, report)

        monkeypatch.setattr(SqliteInsightStore, "record", record_after_someone_else)
        with pytest.raises(RunStateError, match="another reviewer"):
            orchestrator.review(run_id, decide(ReviewAction.REJECT, comment="No"))
        with pytest.raises(RunStateError, match="already finished"):
            orchestrator.resume(run_id)

    def test_an_unknown_run_is_reported(self, orchestrator):
        with pytest.raises(RunNotFoundError):
            orchestrator.review("missing", decide(ReviewAction.APPROVE))


class TestRecovery:
    def test_a_report_that_could_not_be_stored_is_not_returned(self, open_app, settings):
        orchestrator = open_app().orchestrator
        run_id = orchestrator.run("C002").run_id
        query_history(settings, "DROP TABLE reports")
        with pytest.raises(StorageError):
            orchestrator.review(run_id, decide(ReviewAction.APPROVE))

        with pytest.raises(RunStateError, match="resume it first"):
            orchestrator.review(run_id, decide(ReviewAction.APPROVE))
        assert open_app().orchestrator.resume(run_id).released

    def test_only_a_stopped_run_can_be_resumed(self, orchestrator):
        with pytest.raises(RunStateError, match="finished"):
            orchestrator.resume(orchestrator.run("C001").run_id)
        with pytest.raises(RunStateError, match="waiting for review"):
            orchestrator.resume(orchestrator.run("C002").run_id)


class TestMemory:
    def test_released_findings_are_recognised_next_time(self, orchestrator):
        first = orchestrator.run("C002")
        assert {item.history.times_reported for item in first.findings} == {0}
        orchestrator.review(first.run_id, decide(ReviewAction.APPROVE))
        second = orchestrator.run("C002")
        assert {item.history.times_reported for item in second.findings} == {1}
        assert {item.history.first_reported_at for item in second.findings} == {NOW}

    def test_rejected_findings_do_not_count(self, orchestrator):
        first = orchestrator.run("C002")
        orchestrator.review(first.run_id, decide(ReviewAction.REJECT, comment="Wrong"))
        assert {f.history.times_reported for f in orchestrator.run("C002").findings} == {0}

    def test_losing_the_history_does_not_stop_the_report(self, orchestrator, settings):
        query_history(settings, "DROP TABLE reports")
        report = orchestrator.run("C002")
        assert report.status is ReportStatus.PARTIAL
        assert {finding.history for finding in report.findings} == {None}


class TestConcurrencyAndLogs:
    def test_parallel_runs_do_not_mix(self, orchestrator):
        clients = ["C001", "C002", "C003", "C004"] * 5
        with ThreadPoolExecutor(8) as pool:
            reports = list(pool.map(orchestrator.run, clients))
        assert [report.client_id for report in reports] == clients
        assert len({report.run_id for report in reports}) == len(clients)
        counts = {report.client_id: len(report.findings) for report in reports}
        assert counts == {"C001": 0, "C002": 5, "C003": 0, "C004": 0}

    def test_logs_trace_the_run_without_client_details(self, orchestrator, tmp_path):
        path = tmp_path / "events.jsonl"
        LogSetup.configure(path)
        run_id = orchestrator.run("C002").run_id
        text = path.read_text()
        events = [json.loads(line) for line in text.splitlines()]
        assert {event["run_id"] for event in events} == {run_id}
        steps = [event["next_step"] for event in events if event["event"] == "route_decided"]
        assert steps == ["data_fetcher", "analyzer", "advisor", "human_review"]
        for private in ("Overseas", "contractor", "85000", "85,000", "18000"):
            assert private not in text


def test_tracing_stays_off_even_when_the_environment_enables_it(open_app, monkeypatch):
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGSMITH_ENDPOINT", "http://127.0.0.1:9")
    get_env_var.cache_clear()
    seen = []

    def answer(_):
        seen.append(tracing_is_enabled())
        return httpx.Response(404)

    try:
        assert tracing_is_enabled()
        open_app(crm_transport=httpx.MockTransport(answer)).orchestrator.run("C001")
    finally:
        monkeypatch.undo()
        get_env_var.cache_clear()
    assert seen == [False]
