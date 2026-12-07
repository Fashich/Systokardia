"""Tests for the selftest checks and the selftest command."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from systokardia.cli.app import app
from systokardia.core import selftest as selftest_module
from systokardia.core.selftest import CHECKS, SELFTEST_SEED, report_dict, run_selftest
from systokardia.ledger import Ledger

runner = CliRunner()
pytestmark = pytest.mark.usefixtures("cli_env")


def test_all_pinned_answers_hold() -> None:
    results = run_selftest()
    assert [r.name for r in results] == [name for name, _ in CHECKS]
    assert all(r.passed for r in results), [r for r in results if not r.passed]


def test_a_wrong_pinned_value_fails_that_check_only(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(selftest_module, "_SHA256_ABC", "0" * 64)
    results = {r.name: r.passed for r in run_selftest()}
    assert results["sha256-known-answer"] is False
    assert results["canonical-json-known-answer"] is True


def test_a_raising_check_is_reported_not_propagated(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom() -> tuple[bool, str]:
        raise RuntimeError("broken")

    monkeypatch.setattr(selftest_module, "CHECKS", (("boom", boom),))
    (result,) = run_selftest()
    assert result.passed is False
    assert "RuntimeError: broken" in result.detail


def test_report_dict_summarizes_pass_state() -> None:
    report = report_dict(run_selftest())
    assert report["passed"] is True
    assert len(report["checks"]) == len(CHECKS)


def test_command_records_to_the_ledger_and_the_chain_verifies(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "ledger.sqlite3"
    first = runner.invoke(app, ["selftest", "--ledger", str(path)])
    second = runner.invoke(app, ["selftest", "--ledger", str(path)])
    assert first.exit_code == 0
    assert second.exit_code == 0
    assert "recorded as r-" in first.output
    with Ledger(path) as ledger:
        runs = ledger.list_runs()
        assert [r.kind for r in runs] == ["selftest", "selftest"]
        assert [r.trials for r in runs] == [0, 0]
        assert ledger.trial_count() == 0
        assert runs[0].seed == SELFTEST_SEED
        assert runs[0].config_hash == runs[1].config_hash
        assert runs[0].result_hash == runs[1].result_hash
        assert ledger.verify_chain() == []
    checked = runner.invoke(app, ["ledger", "check", "--ledger", str(path)])
    assert "Ledger intact: 2 runs" in checked.output


def test_command_json_output(tmp_path: Path) -> None:
    path = tmp_path / "ledger.sqlite3"
    result = runner.invoke(app, ["selftest", "--ledger", str(path), "--json"])
    data = json.loads(result.output)
    assert data["passed"] is True
    assert data["run_id"].startswith("r-")


def test_no_record_leaves_no_ledger_behind(tmp_path: Path) -> None:
    path = tmp_path / "ledger.sqlite3"
    result = runner.invoke(app, ["selftest", "--ledger", str(path), "--no-record"])
    assert result.exit_code == 0
    assert "recorded as" not in result.output
    assert not path.exists()
    as_json = runner.invoke(app, ["selftest", "--ledger", str(path), "--no-record", "--json"])
    assert json.loads(as_json.output)["run_id"] is None


def test_failing_selftest_exits_nonzero(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(selftest_module, "_SHA256_ABC", "0" * 64)
    result = runner.invoke(app, ["selftest", "--ledger", str(tmp_path / "l.sqlite3")])
    assert result.exit_code == 1
    assert "FAIL sha256-known-answer" in result.output
