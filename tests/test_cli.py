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

from conftest import REGISTRATION_SAMPLE, TEST_SCHEMA, sample_registration_data, sample_table
from systokardia import __version__
from systokardia.cli.app import app, main
from systokardia.data import DataHome, store_dataset, write_parquet
from systokardia.ledger import DatasetInput, Ledger, RunInput

runner = CliRunner()
pytestmark = pytest.mark.usefixtures("cli_env")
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


# Data cache commands --------------------------------------------------------------------------


def stored_home(tmp_path: Path) -> tuple[Path, Path]:
    """Store two periods of the hand-built test table; return the home and ledger paths."""
    home = DataHome.resolve(tmp_path / "home")
    ledger_path = tmp_path / "ledger.sqlite3"
    with Ledger(ledger_path) as ledger:
        for period in ("2025-01", "2025-02"):
            store_dataset(
                home,
                ledger,
                sample_table(),
                schema=TEST_SCHEMA,
                provider="testprov",
                symbol="TESTSYM",
                dataset="trades",
                period=period,
                now=MOMENT,
            )
    return home.root, ledger_path


def test_data_ls_lists_files_and_records(tmp_path: Path) -> None:
    home, ledger_path = stored_home(tmp_path)
    stray = home / "parquet" / "testprov" / "TESTSYM" / "trades" / "2025-03.parquet"
    write_parquet(sample_table(), stray, TEST_SCHEMA)
    changed = home / "parquet" / "testprov" / "TESTSYM" / "trades" / "2025-02.parquet"
    changed.chmod(0o644)
    changed.write_bytes(changed.read_bytes() + b"x")
    args = ["data", "ls", "--home", str(home), "--ledger", str(ledger_path)]
    table = runner.invoke(app, args)
    assert table.exit_code == 0, table.output
    assert "ds-20261207-0001" in table.output
    assert "file changed" in table.output
    assert "no record" in table.output
    rows = json.loads(runner.invoke(app, [*args, "--json"]).output)
    assert [(r["period"], r["status"]) for r in rows] == [
        ("2025-01", "ok"),
        ("2025-02", "file changed"),
        ("2025-03", "no record"),
    ]
    assert rows[0]["dataset_id"] == "ds-20261207-0001"
    assert rows[0]["rows"] == 3
    assert len(rows[0]["content_hash"]) == 64
    assert rows[2]["dataset_id"] is None


def test_data_ls_reports_records_whose_file_is_gone(tmp_path: Path) -> None:
    home, ledger_path = stored_home(tmp_path)
    gone = home / "parquet" / "testprov" / "TESTSYM" / "trades" / "2025-01.parquet"
    gone.chmod(0o644)
    gone.unlink()
    args = ["data", "ls", "--home", str(home), "--ledger", str(ledger_path), "--json"]
    rows = json.loads(runner.invoke(app, args).output)
    assert [(r["period"], r["status"]) for r in rows] == [
        ("2025-01", "file missing"),
        ("2025-02", "ok"),
    ]


def test_data_ls_on_an_empty_home(tmp_path: Path) -> None:
    args = ["data", "ls", "--home", str(tmp_path / "home"), "--ledger", str(tmp_path / "none")]
    result = runner.invoke(app, args)
    assert result.exit_code == 0
    assert "No datasets." in result.output
    assert not (tmp_path / "none").exists()
    assert json.loads(runner.invoke(app, [*args, "--json"]).output) == []


def test_data_query_prints_rows(tmp_path: Path) -> None:
    home, _ = stored_home(tmp_path)
    args = ["data", "query", "SELECT count(*) AS n, min(price) AS low FROM data"]
    args += ["--dataset", "testprov/TESTSYM/trades", "--home", str(home)]
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    lines = [line.split() for line in result.output.splitlines() if line.strip()]
    assert lines[0] == ["n", "low"]
    assert "6" in result.output
    assert json.loads(runner.invoke(app, [*args, "--json"]).output) == [{"n": 6, "low": 10.5}]


def test_data_query_limits_printed_rows(tmp_path: Path) -> None:
    home, _ = stored_home(tmp_path)
    args = ["data", "query", "SELECT trade_id FROM data", "--home", str(home)]
    args += ["--dataset", "testprov/TESTSYM/trades", "--max-rows", "2"]
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    assert "showing 2 of 6 rows" in result.output


@pytest.mark.parametrize(
    ("dataset", "message"),
    [
        ("testprov/TESTSYM", "PROVIDER/SYMBOL/DATASET"),
        ("testprov/TESTSYM/none", "no files for testprov/TESTSYM/none"),
        ("testprov/../trades", "symbol"),
    ],
)
def test_data_query_errors_are_clean(tmp_path: Path, dataset: str, message: str) -> None:
    home, _ = stored_home(tmp_path)
    args = ["data", "query", "SELECT 1", "--dataset", dataset, "--home", str(home)]
    result = runner.invoke(app, args)
    assert result.exit_code == 1
    assert message in result.output
    assert "Traceback" not in result.output


def test_data_query_refuses_writes(tmp_path: Path) -> None:
    home, _ = stored_home(tmp_path)
    out = (tmp_path / "escape.csv").as_posix()
    args = ["data", "query", f"COPY data TO '{out}'", "--dataset", "testprov/TESTSYM/trades"]
    result = runner.invoke(app, [*args, "--home", str(home)])
    assert result.exit_code == 1
    assert not (tmp_path / "escape.csv").exists()


def test_data_ls_flags_changed_content_with_earlier_records(tmp_path: Path) -> None:
    home, ledger_path = stored_home(tmp_path)
    with Ledger(ledger_path) as ledger:
        first = ledger.list_datasets()[0]
        for content in ("cc" * 32, "dd" * 32):
            data = first.model_dump(include=set(DatasetInput.model_fields))
            data["content_hash"] = content
            ledger.record_dataset(DatasetInput.model_validate(data), now=MOMENT)
    args = ["data", "ls", "--home", str(home), "--ledger", str(ledger_path)]
    rows = json.loads(runner.invoke(app, [*args, "--json"]).output)
    assert [(r["period"], r["content_changed"], r["earlier_records"]) for r in rows] == [
        ("2025-01", True, 2),
        ("2025-02", False, 0),
    ]
    assert rows[0]["dataset_id"] == "ds-20261207-0004"
    assert rows[0]["content_hash"] == "dd" * 32
    assert rows[0]["status"] == "ok"
    table = runner.invoke(app, args).output
    assert "changed (2 earlier)" in table


def test_data_ls_does_not_flag_a_new_file_hash_with_the_same_content(tmp_path: Path) -> None:
    home, ledger_path = stored_home(tmp_path)
    with Ledger(ledger_path) as ledger:
        data = ledger.list_datasets()[0].model_dump(include=set(DatasetInput.model_fields))
        data["file_hash"] = "ee" * 32
        ledger.record_dataset(DatasetInput.model_validate(data), now=MOMENT)
    args = ["data", "ls", "--home", str(home), "--ledger", str(ledger_path), "--json"]
    rows = json.loads(runner.invoke(app, args).output)
    assert (rows[0]["content_changed"], rows[0]["earlier_records"]) == (False, 1)
    assert rows[0]["status"] == "file changed"


def test_restoring_an_identical_file_adds_no_record(tmp_path: Path) -> None:
    home, ledger_path = stored_home(tmp_path)
    gone = home / "parquet" / "testprov" / "TESTSYM" / "trades" / "2025-01.parquet"
    gone.chmod(0o644)
    gone.unlink()
    with Ledger(ledger_path) as ledger:
        before = ledger.list_datasets()
        again = store_dataset(
            DataHome.resolve(home),
            ledger,
            sample_table(),
            schema=TEST_SCHEMA,
            provider="testprov",
            symbol="TESTSYM",
            dataset="trades",
            period="2025-01",
            now=MOMENT,
        )
        assert again == before[0]
        assert ledger.list_datasets() == before


# Default ledger in the data home --------------------------------------------------------------


def test_the_default_ledger_lives_in_the_data_home(cli_env: Path) -> None:
    result = runner.invoke(app, ["selftest"])
    assert result.exit_code == 0, result.output
    assert (cli_env / "home" / "ledger.sqlite").is_file()
    assert not (cli_env / ".systokardia").exists()
    assert "warning" not in result.output


def test_the_old_ledger_is_used_with_a_warning(cli_env: Path) -> None:
    legacy = cli_env / ".systokardia" / "ledger.sqlite3"
    legacy.parent.mkdir()
    run_id = record_runs(legacy, 1)[0]
    result = runner.invoke(app, ["ledger", "ls", "--json"])
    assert result.exit_code == 0
    assert [r["run_id"] for r in json.loads(result.stdout)] == [run_id]
    assert "warning: using the old ledger" in result.stderr
    assert "systokardia ledger copy" in result.stderr
    assert not (cli_env / "home" / "ledger.sqlite").exists()


def test_the_new_ledger_wins_when_both_exist(cli_env: Path) -> None:
    legacy = cli_env / ".systokardia" / "ledger.sqlite3"
    legacy.parent.mkdir()
    record_runs(legacy, 1)
    (cli_env / "home").mkdir()
    record_runs(cli_env / "home" / "ledger.sqlite", 2)
    result = runner.invoke(app, ["ledger", "ls", "--json"])
    assert len(json.loads(result.stdout)) == 2
    assert result.stderr == ""


def test_an_explicit_ledger_needs_no_warning(cli_env: Path) -> None:
    legacy = cli_env / ".systokardia" / "ledger.sqlite3"
    legacy.parent.mkdir()
    record_runs(legacy, 1)
    result = runner.invoke(app, ["ledger", "ls", "--ledger", str(legacy), "--json"])
    assert len(json.loads(result.stdout)) == 1
    assert result.stderr == ""


def test_home_option_moves_the_default_ledger(cli_env: Path) -> None:
    other = cli_env / "other-home"
    result = runner.invoke(app, ["selftest", "--home", str(other)])
    assert result.exit_code == 0, result.output
    assert (other / "ledger.sqlite").is_file()


def test_ledger_copy_copies_the_old_ledger(cli_env: Path) -> None:
    legacy = cli_env / ".systokardia" / "ledger.sqlite3"
    legacy.parent.mkdir()
    ids = record_runs(legacy, 2)
    before = legacy.read_bytes()
    result = runner.invoke(app, ["ledger", "copy"])
    assert result.exit_code == 0, result.output
    target = cli_env / "home" / "ledger.sqlite"
    assert f"copied 2 records from {legacy.resolve()} to {target}" in result.output
    assert "left in place" in result.output
    assert legacy.read_bytes() == before
    listed = runner.invoke(app, ["ledger", "ls", "--json"])
    assert [r["run_id"] for r in json.loads(listed.stdout)] == ids
    assert listed.stderr == ""
    again = runner.invoke(app, ["ledger", "copy"])
    assert again.exit_code == 1
    assert "already exists" in again.output


def test_ledger_copy_from_another_file(cli_env: Path) -> None:
    source = cli_env / "elsewhere.sqlite3"
    record_runs(source, 1)
    result = runner.invoke(app, ["ledger", "copy", "--from", str(source)])
    assert result.exit_code == 0, result.output
    assert (cli_env / "home" / "ledger.sqlite").is_file()


def test_ledger_copy_without_an_old_ledger_fails_cleanly(cli_env: Path) -> None:
    result = runner.invoke(app, ["ledger", "copy"])
    assert result.exit_code == 1
    assert "no ledger at" in result.output
    assert "Traceback" not in result.output
