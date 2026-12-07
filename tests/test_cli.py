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

from conftest import REGISTRATION_SAMPLE, sample_registration_data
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
                    run_kind="exploration",
                    config={"window": 256 + index},
                    seed=7,
                    data_hash="ab" * 32,
                    result={"ok": True},
                    family="h1" if index == 1 else None,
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
    assert "exploration" in result.output
    assert "h1" in result.output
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
    assert any(line.split() == ["code_version", "test"] for line in text.output.splitlines())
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


# Hypothesis registration (ADR 0006) -------------------------------------------------------------


def write_registration(directory: Path, **overrides: object) -> Path:
    data = sample_registration_data()
    data.update(overrides)
    path = directory / f"registration-{len(list(directory.glob('*.json')))}.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_hypothesis_register_text_and_json(tmp_path: Path) -> None:
    path = tmp_path / "ledger.sqlite3"
    first = runner.invoke(
        app, ["hypothesis", "register", str(REGISTRATION_SAMPLE), "--ledger", str(path)]
    )
    assert first.exit_code == 0, first.output
    assert "registered reg-" in first.output
    assert "family        test-family" in first.output
    assert "max_trials    6" in first.output
    reg_id = first.output.split()[1]
    amended = write_registration(tmp_path, supersedes=reg_id, title="Amended")
    second = runner.invoke(
        app, ["hypothesis", "register", str(amended), "--ledger", str(path), "--json"]
    )
    assert second.exit_code == 0, second.output
    data = json.loads(second.output)
    assert data["supersedes"] == reg_id
    assert data["max_trials"] == 6
    assert len(data["content_hash"]) == 64


def test_hypothesis_register_rejects_a_bad_file(tmp_path: Path) -> None:
    path = tmp_path / "ledger.sqlite3"
    bad = write_registration(tmp_path, family="Not A Slug")
    result = runner.invoke(app, ["hypothesis", "register", str(bad), "--ledger", str(path)])
    assert result.exit_code == 1
    assert "error:" in result.output
    assert "family" in result.output
    assert "Traceback" not in result.output


def test_hypothesis_register_rejects_an_unknown_supersedes(tmp_path: Path) -> None:
    path = tmp_path / "ledger.sqlite3"
    bad = write_registration(tmp_path, supersedes="reg-20200101-01")
    result = runner.invoke(app, ["hypothesis", "register", str(bad), "--ledger", str(path)])
    assert result.exit_code == 1
    assert "error: supersedes unknown registration reg-20200101-01" in result.output


def register_samples(path: Path, tmp_path: Path) -> list[str]:
    ids = []
    for family in ("test-family", "other-family"):
        file = write_registration(tmp_path, family=family)
        result = runner.invoke(app, ["hypothesis", "register", str(file), "--ledger", str(path)])
        assert result.exit_code == 0, result.output
        ids.append(result.output.split()[1])
    return ids


def test_hypothesis_ls(tmp_path: Path) -> None:
    path = tmp_path / "ledger.sqlite3"
    missing = runner.invoke(app, ["hypothesis", "ls", "--ledger", str(path)])
    assert "No registrations recorded." in missing.output
    assert not path.exists()
    ids = register_samples(path, tmp_path)
    table = runner.invoke(app, ["hypothesis", "ls", "--ledger", str(path)])
    assert table.exit_code == 0
    for reg_id in ids:
        assert reg_id in table.output
    assert "other-family" in table.output
    filtered = runner.invoke(
        app, ["hypothesis", "ls", "--ledger", str(path), "--family", "other-family", "--json"]
    )
    assert [r["registration_id"] for r in json.loads(filtered.output)] == ids[1:]


def test_hypothesis_show(tmp_path: Path) -> None:
    path = tmp_path / "ledger.sqlite3"
    reg_id = register_samples(path, tmp_path)[0]
    text = runner.invoke(app, ["hypothesis", "show", reg_id, "--ledger", str(path)])
    assert text.exit_code == 0, text.output
    assert f"registration_id  {reg_id}" in text.output
    assert "supersedes       -" in text.output
    assert "t1 (greater, test_metric)" in text.output
    assert "baselines: naive" in text.output
    assert "window: 128, 256, 512" in text.output
    assert "calibration: 2024-01-01 to 2024-07-01" in text.output
    assert "alpha: 0.05" in text.output
    data = json.loads(
        runner.invoke(app, ["hypothesis", "show", reg_id, "--ledger", str(path), "--json"]).output
    )
    assert data["registration_id"] == reg_id
    assert data["grid"]["parameters"]["window"] == [128, 256, 512]


def test_hypothesis_show_errors(tmp_path: Path) -> None:
    path = tmp_path / "ledger.sqlite3"
    none = runner.invoke(app, ["hypothesis", "show", "reg-20200101-01", "--ledger", str(path)])
    assert none.exit_code == 1
    assert "error: no ledger at" in none.output
    register_samples(path, tmp_path)
    unknown = runner.invoke(app, ["hypothesis", "show", "reg-20200101-01", "--ledger", str(path)])
    assert unknown.exit_code == 1
    assert "error: no registration with id reg-20200101-01" in unknown.output


def test_ledger_ls_families(tmp_path: Path) -> None:
    path = tmp_path / "ledger.sqlite3"
    empty = runner.invoke(app, ["ledger", "ls", "--families", "--ledger", str(path)])
    assert "No families registered." in empty.output
    ids = register_samples(path, tmp_path)
    table = runner.invoke(app, ["ledger", "ls", "--families", "--ledger", str(path)])
    assert table.exit_code == 0
    assert "test-family" in table.output
    assert "unreported" in table.output
    for reg_id in ids:
        assert reg_id in table.output
    data = json.loads(
        runner.invoke(app, ["ledger", "ls", "--families", "--ledger", str(path), "--json"]).output
    )
    assert [(f["family_id"], f["status"], f["registrations"]) for f in data] == [
        ("test-family", "unreported", 1),
        ("other-family", "unreported", 1),
    ]


def test_ledger_check_counts_every_record_type(tmp_path: Path) -> None:
    path = tmp_path / "ledger.sqlite3"
    record_runs(path, 1)
    register_samples(path, tmp_path)
    result = runner.invoke(app, ["ledger", "check", "--ledger", str(path)])
    assert result.exit_code == 0
    assert "Ledger intact: 1 runs, 2 families, 2 registrations, hash chain verified." in (
        result.output
    )


def test_ledger_ls_marks_repeated_trials(tmp_path: Path) -> None:
    path = tmp_path / "ledger.sqlite3"
    with Ledger(path) as ledger:
        for _ in range(2):
            ledger.append(
                RunInput(
                    kind="ecg",
                    run_kind="exploration",
                    config={"window": 256},
                    seed=7,
                    family="h1",
                    result={"ok": True},
                ),
                now=MOMENT,
                code_version="test",
            )
    data = json.loads(runner.invoke(app, ["ledger", "ls", "--ledger", str(path), "--json"]).output)
    assert [(r["counted"], r["trial_index"]) for r in data] == [(True, 1), (False, 1)]
    table = runner.invoke(app, ["ledger", "ls", "--ledger", str(path)]).output
    assert "run kind" in table
    assert "=1" in table


def test_families_and_registrations_show_evaluation_fields(tmp_path: Path) -> None:
    path = tmp_path / "ledger.sqlite3"
    reg_id = register_samples(path, tmp_path)[0]
    families = json.loads(
        runner.invoke(app, ["ledger", "ls", "--families", "--ledger", str(path), "--json"]).output
    )
    assert families[0]["confirmatory_trials"] == 0
    assert families[0]["evaluation_passes"] == 0
    table = runner.invoke(app, ["ledger", "ls", "--families", "--ledger", str(path)]).output
    assert "eval passes" in table
    shown = runner.invoke(app, ["hypothesis", "show", reg_id, "--ledger", str(path)]).output
    assert "post_hoc         False" in shown
