import pytest

from conftest import ROOT
from wealth_advisor.config import AnalysisPolicy, Settings
from wealth_advisor.errors import ConfigurationError

LLM = {"LLM_BASE_URL": "https://llm.example/v1", "LLM_API_KEY": "secret-key", "LLM_MODEL": "m"}


def test_runs_without_a_model():
    assert Settings.from_env({}).llm is None


def test_reads_the_model_settings_and_hides_the_key():
    settings = Settings.from_env(LLM)
    assert settings.llm is not None
    assert "secret-key" not in repr(settings)


@pytest.mark.parametrize("change", [{"LLM_API_KEY": ""}, {"LLM_BASE_URL": "http://llm.example"}])
def test_rejects_settings_that_are_partial_or_unencrypted(change):
    with pytest.raises(ConfigurationError) as error:
        Settings.from_env({**LLM, **change})
    assert "secret-key" not in str(error.value)


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("equity = 25", "equity = 30"),
        ('currency = "USD"', ""),
        ("window_days = 3", "window_days = 0"),
    ],
    ids=["targets do not total 100", "missing currency", "zero window"],
)
def test_rejects_an_invalid_policy(tmp_path, old, new):
    text = (ROOT / "config/policy.toml").read_text()
    assert old in text
    path = tmp_path / "policy.toml"
    path.write_text(text.replace(old, new, 1))
    with pytest.raises(ConfigurationError):
        AnalysisPolicy.load(path)


def test_reports_a_missing_policy(tmp_path):
    with pytest.raises(ConfigurationError):
        AnalysisPolicy.load(tmp_path / "missing.toml")
