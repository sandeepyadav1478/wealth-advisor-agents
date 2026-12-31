"""Long-term memory: every finished report, and which findings a client has had before."""

import sqlite3
from abc import ABC, abstractmethod
from collections.abc import Iterator, Mapping, Sequence
from contextlib import closing, contextmanager
from pathlib import Path

from wealth_advisor.errors import StorageError
from wealth_advisor.models import AdvisoryReport, FindingHistory


class InsightStore(ABC):
    """Every method raises StorageError when the store cannot be used."""

    @abstractmethod
    def record(self, report: AdvisoryReport) -> AdvisoryReport:
        """Save a finished report and return the one on record: the first report for a run wins."""

    @abstractmethod
    def recall(self, client_id: str, fingerprints: Sequence[str]) -> Mapping[str, FindingHistory]:
        """Return how often each finding appeared in this client's released reports."""


class SqliteInsightStore(InsightStore):
    _SCHEMA = """
        CREATE TABLE IF NOT EXISTS reports (
            run_id TEXT PRIMARY KEY,
            client_id TEXT NOT NULL,
            generated_at TEXT NOT NULL,
            released INTEGER NOT NULL,
            report_json TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS report_findings (
            run_id TEXT NOT NULL REFERENCES reports (run_id),
            fingerprint TEXT NOT NULL,
            PRIMARY KEY (run_id, fingerprint)
        );
        CREATE INDEX IF NOT EXISTS findings_by_fingerprint ON report_findings (fingerprint);
    """

    def __init__(self, path: Path) -> None:
        self._path = path
        with self._connect() as connection:
            connection.executescript(self._SCHEMA)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        try:
            with closing(sqlite3.connect(self._path, timeout=10)) as connection, connection:
                yield connection
        except sqlite3.Error as error:
            raise StorageError("the report history is unavailable") from error

    def record(self, report: AdvisoryReport) -> AdvisoryReport:
        with self._connect() as connection:
            inserted = connection.execute(
                "INSERT INTO reports VALUES (?, ?, ?, ?, ?) ON CONFLICT (run_id) DO NOTHING",
                (
                    report.run_id,
                    report.client_id,
                    report.generated_at.isoformat(),
                    report.released,
                    report.model_dump_json(),
                ),
            )
            if inserted.rowcount == 1:
                connection.executemany(
                    "INSERT INTO report_findings VALUES (?, ?)",
                    [(report.run_id, finding.fingerprint) for finding in report.findings],
                )
                return report
            (stored_json,) = connection.execute(
                "SELECT report_json FROM reports WHERE run_id = ?", (report.run_id,)
            ).fetchone()
        return AdvisoryReport.model_validate_json(stored_json)

    def recall(self, client_id: str, fingerprints: Sequence[str]) -> Mapping[str, FindingHistory]:
        history: dict[str, FindingHistory] = {}
        with self._connect() as connection:
            for fingerprint in fingerprints:
                count, first = connection.execute(
                    """
                    SELECT COUNT(*), MIN(reports.generated_at)
                    FROM report_findings JOIN reports USING (run_id)
                    WHERE fingerprint = ? AND client_id = ? AND released = 1
                    """,
                    (fingerprint, client_id),
                ).fetchone()
                history[fingerprint] = FindingHistory(times_reported=count, first_reported_at=first)
        return history
