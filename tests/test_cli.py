import json

import pytest

from conftest import ROOT
from wealth_advisor.cli import CommandLine


@pytest.fixture(autouse=True)
def project_directory(tmp_path, monkeypatch):
    """Run from an empty directory that holds only the input files."""
    for name in ("config", "data"):
        (tmp_path / name).symlink_to(ROOT / name)
    monkeypatch.chdir(tmp_path)
    for name in ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL"):
        monkeypatch.delenv(name, raising=False)


def test_run_then_approve(capsys):
    assert CommandLine().execute(["run", "C002"]) == 0
    output = capsys.readouterr()
    report = json.loads(output.out)
    assert report["review"]["status"] == "pending"
    assert f"review {report['run_id']} --decision approve" in output.err

    arguments = ["review", report["run_id"], "--decision", "approve", "--reviewer", "A. Reviewer"]
    assert CommandLine().execute(arguments) == 0
    assert json.loads(capsys.readouterr().out)["released"] is True


def test_a_failed_report_has_a_failing_exit_code(capsys):
    assert CommandLine().execute(["run", "C999"]) == 1
    assert json.loads(capsys.readouterr().out)["status"] == "failed"


@pytest.mark.parametrize("client_id", ["../../etc/passwd", "c001", "", "C001\n"])
def test_rejects_an_unsafe_client_id(client_id):
    with pytest.raises(SystemExit) as error:
        CommandLine().execute(["run", client_id])
    assert error.value.code == 2


def test_explains_a_bad_decision(capsys):
    arguments = ["review", "missing", "--decision", "reject", "--reviewer", "A. Reviewer"]
    assert CommandLine().execute(arguments) == 1
    assert "a rejection needs a comment" in capsys.readouterr().err


def test_explains_bad_settings(capsys, monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "only-this-one")
    assert CommandLine().execute(["run", "C001"]) == 1
    assert "LLM_API_KEY" in capsys.readouterr().err
