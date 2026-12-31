"""Command line. The report goes to standard output; everything else to standard error."""

import argparse
import os
import sqlite3
import sys
from collections.abc import Sequence

from pydantic import TypeAdapter, ValidationError

from wealth_advisor.application import Application
from wealth_advisor.config import Settings
from wealth_advisor.errors import WealthAdvisorError
from wealth_advisor.models import (
    AdvisoryReport,
    ClientId,
    Clock,
    ReportStatus,
    ReviewAction,
    ReviewDecision,
    ReviewStatus,
)
from wealth_advisor.observability import LogSetup
from wealth_advisor.tools.portfolio import describe


class CommandLine:
    def __init__(self) -> None:
        self._parser = argparse.ArgumentParser(prog="wealth-advisor", description=__doc__)
        commands = self._parser.add_subparsers(dest="command", required=True)

        run = commands.add_parser("run", help="analyze a client and produce a report")
        run.add_argument("client_id", type=self._client_id)

        review = commands.add_parser("review", help="decide on a report that is waiting")
        review.add_argument("run_id")
        review.add_argument(
            "--decision", required=True, choices=[item.value for item in ReviewAction]
        )
        review.add_argument("--reviewer", required=True, help="who is making the decision")
        review.add_argument("--comment", help="required when rejecting")
        review.add_argument("--summary", help="replacement summary, required when editing")

        resume = commands.add_parser("resume", help="continue a run that stopped part way")
        resume.add_argument("run_id")

    def execute(self, arguments: Sequence[str] | None = None) -> int:
        options = self._parser.parse_args(arguments)
        try:
            report = self._dispatch(options)
        except ValidationError as error:
            print(f"error: {describe(error)}", file=sys.stderr)
            return 1
        except WealthAdvisorError as error:
            print(f"error: {error}", file=sys.stderr)
            return 1
        except (OSError, sqlite3.Error) as error:
            print(f"error: storage is unavailable: {error}", file=sys.stderr)
            return 1
        print(report.model_dump_json(indent=2))
        self._explain(report)
        return 1 if report.status is ReportStatus.FAILED else 0

    def _dispatch(self, options: argparse.Namespace) -> AdvisoryReport:
        settings = Settings.from_env(os.environ)
        with Application(settings) as application:
            LogSetup.configure(settings.state_dir / "events.jsonl")
            orchestrator = application.orchestrator
            if options.command == "run":
                return orchestrator.run(options.client_id)
            if options.command == "resume":
                return orchestrator.resume(options.run_id)
            decision = ReviewDecision(
                action=options.decision,
                reviewer=options.reviewer,
                decided_at=Clock().now(),
                comment=options.comment,
                revised_summary=options.summary,
            )
            return orchestrator.review(options.run_id, decision)

    @staticmethod
    def _client_id(value: str) -> str:
        try:
            return TypeAdapter(ClientId).validate_python(value)
        except ValidationError:
            raise argparse.ArgumentTypeError("use capital letters and digits only") from None

    @staticmethod
    def _explain(report: AdvisoryReport) -> None:
        if report.review.status is not ReviewStatus.PENDING:
            return
        reasons = "; ".join(report.review.reasons)
        print(
            f"\nHeld for review ({reasons}). To release it:\n"
            f"  wealth-advisor review {report.run_id} --decision approve --reviewer NAME",
            file=sys.stderr,
        )


def main() -> int:
    return CommandLine().execute()


if __name__ == "__main__":
    sys.exit(main())
