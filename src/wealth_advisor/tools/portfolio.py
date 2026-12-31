"""Loads client financial data and sets aside any record that cannot be trusted."""

import json
from decimal import Decimal
from pathlib import Path
from typing import Any, ClassVar, NoReturn, TypeVar

from pydantic import ValidationError

from wealth_advisor.errors import PermanentToolError
from wealth_advisor.models import (
    ClientPortfolio,
    DataIssue,
    DomainModel,
    Holding,
    Transaction,
)
from wealth_advisor.tools.base import Tool
from wealth_advisor.tools.contracts import LoadedPortfolio, LoadPortfolio

RecordT = TypeVar("RecordT", bound=DomainModel)


def describe(error: ValidationError) -> str:
    """List what is wrong without repeating the rejected values."""
    return "; ".join(
        f"{'.'.join(str(part) for part in item['loc']) or 'record'}: {item['msg']}"
        for item in error.errors(include_url=False, include_input=False)
    )


class PortfolioParser:
    """Turns raw JSON into a portfolio.

    A bad header stops the load. A bad row is left out and reported, so one broken
    record neither blocks the client's report nor changes it silently.
    """

    def __init__(self, supported_currency: str) -> None:
        self._supported_currency = supported_currency

    def parse(self, client_id: str, raw: Any) -> LoadedPortfolio:
        if not isinstance(raw, dict):
            raise PermanentToolError("client data must be a JSON object")
        issues: list[DataIssue] = []
        rows = {name: self._rows(raw, name) for name in ("holdings", "transactions")}
        header = self._header(
            client_id, {name: value for name, value in raw.items() if name not in rows}
        )
        if header.cash_balance is None:
            issues.append(DataIssue(source="portfolio", message="cash_balance is missing"))

        holdings = self._parse_rows(Holding, rows["holdings"], "symbol", issues)
        parsed = self._parse_rows(Transaction, rows["transactions"], "transaction_id", issues)
        portfolio = header.model_copy(
            update={
                "holdings": tuple(holdings),
                "holdings_complete": len(holdings) == len(rows["holdings"]),
                "transactions": tuple(self._accept(header, parsed, issues)),
            }
        )
        return LoadedPortfolio(portfolio=portfolio, issues=tuple(issues))

    def _header(self, client_id: str, fields: dict[str, Any]) -> ClientPortfolio:
        try:
            header = ClientPortfolio.model_validate(fields)
        except ValidationError as error:
            raise PermanentToolError(f"client data is invalid: {describe(error)}") from error
        if header.client_id != client_id:
            raise PermanentToolError("client data belongs to a different client")
        if header.period_start > header.as_of:
            raise PermanentToolError("period_start is after as_of")
        if header.base_currency != self._supported_currency:
            raise PermanentToolError(
                f"the policy covers {self._supported_currency} portfolios, "
                f"not {header.base_currency}"
            )
        return header

    @staticmethod
    def _rows(raw: dict[str, Any], name: str) -> list[Any]:
        rows = raw.get(name)
        if not isinstance(rows, list):
            raise PermanentToolError(f"client data needs a list of {name}")
        return rows

    @staticmethod
    def _parse_rows(
        model: type[RecordT], rows: list[Any], id_field: str, issues: list[DataIssue]
    ) -> list[RecordT]:
        parsed: list[RecordT] = []
        for position, row in enumerate(rows, start=1):
            try:
                parsed.append(model.model_validate(row))
            except ValidationError as error:
                identifier = row.get(id_field) if isinstance(row, dict) else None
                record = identifier if isinstance(identifier, str) else f"row {position}"
                source = model.__name__.lower()
                issues.append(DataIssue(source=source, message=describe(error), record=record))
        return parsed

    @staticmethod
    def _accept(
        header: ClientPortfolio, transactions: list[Transaction], issues: list[DataIssue]
    ) -> list[Transaction]:
        accepted: dict[str, Transaction] = {}
        for transaction in transactions:
            if transaction.transaction_id in accepted:
                problem = "transaction_id is already used by another record"
            elif not header.period_start <= transaction.booked_on <= header.as_of:
                problem = "booked_on is outside the statement period"
            elif transaction.currency != header.base_currency:
                problem = f"currency is not {header.base_currency}"
            else:
                accepted[transaction.transaction_id] = transaction
                continue
            record = transaction.transaction_id
            issues.append(DataIssue(source="transaction", message=problem, record=record))
        return list(accepted.values())


class LoadPortfolioTool(Tool[LoadPortfolio, LoadedPortfolio]):
    """Reads one JSON file per client."""

    name: ClassVar[str] = "load_portfolio"
    request_type: ClassVar = LoadPortfolio

    def __init__(self, clients_dir: Path, parser: PortfolioParser) -> None:
        self._clients_dir = clients_dir
        self._parser = parser

    def execute(self, request: LoadPortfolio) -> LoadedPortfolio:
        path = self._clients_dir / f"{request.client_id}.json"
        try:
            raw = json.loads(
                path.read_text("utf-8"),
                parse_float=Decimal,
                parse_constant=self._reject_constant,
            )
        except FileNotFoundError as error:
            raise PermanentToolError("no financial data exists for this client") from error
        except OSError as error:
            raise PermanentToolError("client data could not be read") from error
        except ValueError as error:
            raise PermanentToolError("client data is not valid JSON") from error
        return self._parser.parse(request.client_id, raw)

    @staticmethod
    def _reject_constant(name: str) -> NoReturn:
        raise ValueError(f"{name} is not a valid amount")
