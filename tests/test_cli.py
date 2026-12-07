"""Tests for the command-line commands."""

from __future__ import annotations

import json
import runpy
import sqlite3
import sys
from datetime import UTC, datetime
from pathlib import Path

import pytest
from typer.testing import CliRunner

from systokardia import __version__
from systokardia.cli.app import app, main
from systokardia.ledger import Ledger, RunInput

runner = CliRunner()
FIXTURE = Path(__file__).parent / "fixtures" / "aggtrades_sample.csv"
MOMENT = datetime(2026, 12, 7, 9, 30, tzinfo=UTC)


def record_runs(path: Path, count: int = 2) -> list[str]:
    with Ledger(path) as ledger:
        return [
            ledger.append(
                RunInput(
                    kind="ecg",
                    config={"window": 256},
                    seed=7,
                    data_hash="ab" * 32,
                    result={"ok": True},
                    hypothesis="H1" if index == 1 else None,
                ),
                now=MOMENT,
                code_version="test",
            ).run_id
            for index in range(count)
        ]


def test_no_arguments_shows_help() -> None:
    result = runner.invoke(app, [])
    assert "Usage" in result.output
    assert "ledger" in result.output


def test_ledger_ls_without_a_ledger_file_is_empty(tmp_path: Path) -> None:
    missing = tmp_path / "none.sqlite3"
    result = runner.invoke(app, ["ledger", "ls", "--ledger", str(missing)])
    assert result.exit_code == 0
    assert "No runs recorded." in result.output
    assert not missing.exists()
    as_json = runner.invoke(app, ["ledger", "ls", "--ledger", str(missing), "--json"])
    assert json.loads(as_json.output) == []


def test_ledger_ls_lists_runs_in_a_table(tmp_path: Path) -> None:
    path = tmp_path / "ledger.sqlite3"
    ids = record_runs(path)
    result = runner.invoke(app, ["ledger", "ls", "--ledger", str(path)])
    assert result.exit_code == 0
    for run_id in ids:
        assert run_id in result.output
    assert "exploratory" in result.output
    assert "registered" in result.output
    assert "abababab" in result.output


def test_ledger_ls_json_and_limit_and_alias(tmp_path: Path) -> None:
    path = tmp_path / "ledger.sqlite3"
    ids = record_runs(path, 3)
    as_json = runner.invoke(app, ["ledger", "ls", "--ledger", str(path), "--json", "--limit", "2"])
    assert [r["run_id"] for r in json.loads(as_json.output)] == ids[-2:]
    alias = runner.invoke(app, ["ledger", "list", "--ledger", str(path), "--json"])
    assert len(json.loads(alias.output)) == 3


def test_ledger_path_can_come_from_the_environment(tmp_path: Path) -> None:
    path = tmp_path / "env-ledger.sqlite3"
    ids = record_runs(path, 1)
    result = runner.invoke(app, ["ledger", "ls"], env={"SYSTOKARDIA_LEDGER": str(path)})
    assert ids[0] in result.output


def test_ledger_show_prints_every_field(tmp_path: Path) -> None:
    path = tmp_path / "ledger.sqlite3"
    run_id = record_runs(path, 1)[0]
    text = runner.invoke(app, ["ledger", "show", run_id, "--ledger", str(path)])
    assert text.exit_code == 0
    assert "record_hash" in text.output
    assert "code_version  test" in text.output
    data = json.loads(
        runner.invoke(app, ["ledger", "show", run_id, "--ledger", str(path), "--json"]).output
    )
    assert data["run_id"] == run_id
    assert data["seed"] == 7


def test_ledger_show_unknown_run_fails_cleanly(tmp_path: Path) -> None:
    path = tmp_path / "ledger.sqlite3"
    record_runs(path, 1)
    result = runner.invoke(app, ["ledger", "show", "r-20200101-0001", "--ledger", str(path)])
    assert result.exit_code == 1
    assert "error: no run with id r-20200101-0001" in result.output


def test_ledger_show_and_check_without_a_ledger_fail_cleanly(tmp_path: Path) -> None:
    missing = str(tmp_path / "none.sqlite3")
    for command in (["ledger", "show", "r-1"], ["ledger", "check"]):
        result = runner.invoke(app, [*command, "--ledger", missing])
        assert result.exit_code == 1
        assert "error: no ledger at" in result.output


def test_ledger_check_passes_on_an_intact_ledger(tmp_path: Path) -> None:
    path = tmp_path / "ledger.sqlite3"
    record_runs(path, 3)
    result = runner.invoke(app, ["ledger", "check", "--ledger", str(path)])
    assert result.exit_code == 0
    assert "Ledger intact: 3 runs" in result.output


def test_ledger_check_reports_tampering(tmp_path: Path) -> None:
    path = tmp_path / "ledger.sqlite3"
    record_runs(path, 2)
    raw = sqlite3.connect(path, isolation_level=None)
    raw.execute("DROP TRIGGER runs_no_update")
    raw.execute("UPDATE runs SET seed = 99 WHERE seq = 1")
    raw.close()
    result = runner.invoke(app, ["ledger", "check", "--ledger", str(path)])
    assert result.exit_code == 1
    assert "record hash does not match" in result.output


def test_data_inspect_text(tmp_path: Path) -> None:
    result = runner.invoke(app, ["data", "inspect", str(FIXTURE)])
    assert result.exit_code == 0
    assert "trades" in result.output
    assert "12" in result.output
    assert "is_buyer_maker: not used, empty" in result.output
    assert "warning: column 'is_buyer_maker' is empty in this file" in result.output


def test_data_inspect_json() -> None:
    result = runner.invoke(app, ["data", "inspect", str(FIXTURE), "--json"])
    data = json.loads(result.output)
    assert data["n_trades"] == 12
    assert len(data["data_hash"]) == 64


def test_data_inspect_missing_file_fails_cleanly(tmp_path: Path) -> None:
    result = runner.invoke(app, ["data", "inspect", str(tmp_path / "nope.csv")])
    assert result.exit_code == 1
    assert "error:" in result.output
    assert "Traceback" not in result.output


def test_main_runs_the_app(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "argv", ["systokardia", "--version"])
    with pytest.raises(SystemExit) as raised:
        main()
    assert raised.value.code == 0
    assert capsys.readouterr().out.strip() == f"systokardia {__version__}"


def test_module_entry_point(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["systokardia", "--version"])
    with pytest.raises(SystemExit) as raised:
        runpy.run_module("systokardia.cli", run_name="__main__")
    assert raised.value.code == 0
