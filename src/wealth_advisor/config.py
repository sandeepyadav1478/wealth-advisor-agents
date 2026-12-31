"""Runtime settings from the environment and analysis policy from a versioned file."""

import tomllib
from collections.abc import Mapping
from decimal import Decimal
from pathlib import Path
from typing import Annotated, Self
from urllib.parse import urlsplit

from pydantic import Field, SecretStr, ValidationError, field_validator, model_validator

from wealth_advisor.errors import ConfigurationError
from wealth_advisor.models import AssetClass, CurrencyCode, DomainModel, NonEmptyText, RiskProfile

PositiveInt = Annotated[int, Field(gt=0)]
PositiveDecimal = Annotated[Decimal, Field(gt=0)]


class UnusualAmountPolicy(DomainModel):
    minimum_history: PositiveInt
    minimum_amount: PositiveDecimal
    minimum_median_multiple: PositiveDecimal
    modified_z_score: PositiveDecimal
    high_amount: PositiveDecimal
    high_wealth_share_percent: PositiveDecimal


class DuplicatePaymentPolicy(DomainModel):
    window_days: PositiveInt
    minimum_amount: PositiveDecimal
    high_amount: PositiveDecimal


class SpendingTrendPolicy(DomainModel):
    recent_months: PositiveInt
    minimum_earlier_months: PositiveInt
    maximum_increase_percent: PositiveDecimal


class AllocationDriftPolicy(DomainModel):
    maximum_drift_points: PositiveDecimal
    high_drift_points: PositiveDecimal
    targets: dict[RiskProfile, dict[AssetClass, Annotated[Decimal, Field(ge=0)]]]

    @model_validator(mode="after")
    def _targets_are_whole(self) -> Self:
        if set(self.targets) != set(RiskProfile):
            raise ValueError("every risk profile needs a target allocation")
        for profile, weights in self.targets.items():
            if set(weights) != set(AssetClass) or sum(weights.values()) != 100:
                raise ValueError(f"{profile} targets must cover every asset class and total 100")
        return self


class LowCashPolicy(DomainModel):
    spending_months: PositiveInt
    minimum_months: PositiveDecimal
    high_months: PositiveDecimal


class AnalysisPolicy(DomainModel):
    version: NonEmptyText
    currency: CurrencyCode
    review_window_days: PositiveInt
    non_spending_categories: frozenset[str]
    unusual_amount: UnusualAmountPolicy
    duplicate_payment: DuplicatePaymentPolicy
    spending_trend: SpendingTrendPolicy
    allocation_drift: AllocationDriftPolicy
    low_cash: LowCashPolicy

    @classmethod
    def load(cls, path: Path) -> Self:
        try:
            return cls.model_validate(tomllib.loads(path.read_text("utf-8"), parse_float=Decimal))
        except OSError as error:
            raise ConfigurationError(f"cannot read policy file {path}") from error
        except (tomllib.TOMLDecodeError, ValidationError) as error:
            raise ConfigurationError(f"invalid policy file {path}: {error}") from error


class LlmSettings(DomainModel):
    base_url: NonEmptyText
    api_key: SecretStr
    model: NonEmptyText
    timeout_seconds: float = 30.0

    @field_validator("base_url")
    @classmethod
    def _key_is_encrypted_in_transit(cls, value: str) -> str:
        url = urlsplit(value)
        if url.scheme != "https" and url.hostname not in {"localhost", "127.0.0.1"}:
            raise ValueError("must use https unless it is a local address")
        return value


class Settings(DomainModel):
    clients_dir: Path = Path("data/clients")
    crm_responses: Path = Path("data/crm_responses.json")
    policy_path: Path = Path("config/policy.toml")
    state_dir: Path = Path("var")
    crm_timeout_seconds: float = 5.0
    max_attempts: PositiveInt = 3
    llm: LlmSettings | None = None

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> Self:
        names = {"base_url": "LLM_BASE_URL", "api_key": "LLM_API_KEY", "model": "LLM_MODEL"}
        values = {field: env.get(name, "").strip() for field, name in names.items()}
        if not any(values.values()):
            return cls()
        if missing := [names[field] for field, value in values.items() if not value]:
            raise ConfigurationError(f"set all LLM variables or none; missing {missing}")
        try:
            return cls(llm=LlmSettings.model_validate(values))
        except ValidationError as error:
            raise ConfigurationError(f"invalid LLM settings: {error}") from error
