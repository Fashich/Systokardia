"""Tests for the append-only ledger."""

from __future__ import annotations

import shutil
import sqlite3
import subprocess
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from systokardia import __version__
from systokardia.core import LedgerError, canonical_json, config_hash, sha256_hex
from systokardia.ledger import GENESIS_HASH, Ledger, RunInput, current_code_version, provenance
from systokardia.ledger import store as ledger_store

DAY1 = datetime(2026, 12, 7, 9, 30, 5, tzinfo=UTC)
DAY2 = datetime(2026, 12, 8, 0, 0, 1, tzinfo=UTC)
CONFIG = {"symbol": "BTCUSDT", "window": 256}
RESULT = {"mean": 0.25}


def make_run(**overrides: object) -> RunInput:
    values: dict[str, object] = {
        "kind": "ecg",
        "run_kind": "exploration",
        "config": CONFIG,
        "seed": 20261206,
        "data_hash": "d" * 64,
        "result": RESULT,
        "metrics": {"sdnn": 14.2},
    }
    values.update(overrides)
    return RunInput(**values)


@pytest.fixture
def ledger(tmp_path: Path) -> Iterator[Ledger]:
    with Ledger(tmp_path / ".systokardia" / "ledger.sqlite3") as handle:
        yield handle


def test_append_derives_every_field(ledger: Ledger) -> None:
    record = ledger.append(make_run(), now=DAY1, code_version="0.0.1+gabc")
    assert record.run_id == "r-20261207-0001"
    assert record.created_at == "2026-12-07T09:30:05Z"
    assert record.config_json == canonical_json(CONFIG)
    assert record.config_hash == sha256_hex(canonical_json(CONFIG).encode("ascii"))
    assert record.result_hash == config_hash(RESULT)
    assert record.status == "exploratory"
    assert record.trials == 1
    assert record.hypothesis is None
    assert record.metrics == {"sdnn": 14.2}
    assert record.code_version == "0.0.1+gabc"
    assert record.prev_hash == GENESIS_HASH
    assert len(record.record_hash) == 64


def test_run_ids_count_per_utc_day(ledger: Ledger) -> None:
    ids = [
        ledger.append(make_run(), now=DAY1).run_id,
        ledger.append(make_run(), now=DAY1).run_id,
        ledger.append(make_run(), now=DAY2).run_id,
    ]
    assert ids == ["r-20261207-0001", "r-20261207-0002", "r-20261208-0001"]


def test_timestamps_are_converted_to_utc(ledger: Ledger) -> None:
    from datetime import timedelta, timezone

    jakarta = timezone(timedelta(hours=7))
    record = ledger.append(make_run(), now=datetime(2026, 12, 8, 5, 0, 0, tzinfo=jakarta))
    assert record.run_id == "r-20261207-0001"
    assert record.created_at == "2026-12-07T22:00:00Z"


def test_chain_links_each_record_to_the_previous(ledger: Ledger) -> None:
    first = ledger.append(make_run(), now=DAY1)
    second = ledger.append(make_run(), now=DAY1)
    assert second.prev_hash == first.record_hash
    assert second.record_hash != first.record_hash
    assert ledger.verify_chain() == []


def test_trials_count_within_a_family(ledger: Ledger) -> None:
    a1 = ledger.append(make_run(config={"w": 1}), now=DAY1)
    a2 = ledger.append(make_run(config={"w": 2}), now=DAY1)
    h1 = ledger.append(make_run(family="h1", config={"w": 1}), now=DAY1)
    h2 = ledger.append(make_run(family="h1", config={"w": 2}), now=DAY1)
    assert (a1.trials, a2.trials, h1.trials, h2.trials) == (1, 2, 1, 2)
    assert h1.status == "exploratory"
    assert h1.run_kind == "exploration"
    assert ledger.trial_count() == 2
    assert ledger.trial_count("h1") == 2
    assert ledger.trial_count("h2") == 0


def test_selftest_runs_are_recorded_but_not_counted(ledger: Ledger) -> None:
    ledger.append(make_run(), now=DAY1)
    check = ledger.append(make_run(kind="selftest", run_kind="selftest"), now=DAY1)
    after = ledger.append(make_run(config={"window": 512}), now=DAY1)
    assert check.trials == 1
    assert after.trials == 2
    assert len(ledger) == 3
    assert ledger.trial_count() == 2


def test_runs_persist_across_reopen(tmp_path: Path) -> None:
    path = tmp_path / "ledger.sqlite3"
    with Ledger(path) as first:
        recorded = first.append(make_run(), now=DAY1)
    with Ledger(path) as second:
        assert second.list_runs() == [recorded]
        assert second.get(recorded.run_id) == recorded
        assert second.append(make_run(), now=DAY1).run_id == "r-20261207-0002"


def test_list_runs_orders_and_limits(ledger: Ledger) -> None:
    ids = [ledger.append(make_run(), now=DAY1).run_id for _ in range(4)]
    assert [r.run_id for r in ledger.list_runs()] == ids
    assert [r.run_id for r in ledger.list_runs(limit=2)] == ids[-2:]


def test_get_unknown_run_raises(ledger: Ledger) -> None:
    with pytest.raises(LedgerError, match="no run with id"):
        ledger.get("r-20260101-0001")


def test_database_refuses_update_and_delete(tmp_path: Path) -> None:
    path = tmp_path / "ledger.sqlite3"
    with Ledger(path) as ledger:
        ledger.append(make_run(), now=DAY1)
    raw = sqlite3.connect(path)
    try:
        with pytest.raises(sqlite3.DatabaseError, match="append-only"):
            raw.execute("UPDATE runs SET seed = 1")
        with pytest.raises(sqlite3.DatabaseError, match="append-only"):
            raw.execute("DELETE FROM runs")
    finally:
        raw.close()


def _tamper(path: Path, statement: str) -> None:
    raw = sqlite3.connect(path, isolation_level=None)
    try:
        raw.execute("DROP TRIGGER runs_no_update")
        raw.execute("DROP TRIGGER runs_no_delete")
        raw.execute(statement)
    finally:
        raw.close()


def test_verify_chain_detects_edited_content(tmp_path: Path) -> None:
    path = tmp_path / "ledger.sqlite3"
    with Ledger(path) as ledger:
        for _ in range(3):
            ledger.append(make_run(), now=DAY1)
    _tamper(path, "UPDATE runs SET seed = 99 WHERE seq = 2")
    with Ledger(path) as ledger:
        problems = ledger.verify_chain()
    assert any("seq 2" in p and "record hash" in p for p in problems)


def test_verify_chain_detects_removed_record(tmp_path: Path) -> None:
    path = tmp_path / "ledger.sqlite3"
    with Ledger(path) as ledger:
        for _ in range(3):
            ledger.append(make_run(), now=DAY1)
    _tamper(path, "DELETE FROM runs WHERE seq = 2")
    with Ledger(path) as ledger:
        problems = ledger.verify_chain()
    assert any("seq 3" in p and "previous hash" in p for p in problems)


def test_verify_chain_detects_config_swap(tmp_path: Path) -> None:
    path = tmp_path / "ledger.sqlite3"
    with Ledger(path) as ledger:
        ledger.append(make_run(), now=DAY1)
    _tamper(path, """UPDATE runs SET config_json = '{"window":1}'""")
    with Ledger(path) as ledger:
        assert any("config hash" in p for p in ledger.verify_chain())


def test_two_handles_never_collide(tmp_path: Path) -> None:
    path = tmp_path / "ledger.sqlite3"
    with Ledger(path) as a, Ledger(path) as b:
        ids = [h.append(make_run(), now=DAY1).run_id for h in (a, b, a, b)]
        assert len(set(ids)) == 4
        assert a.verify_chain() == []
        assert len(b) == 4


def test_a_file_that_is_not_a_ledger_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "notes.txt"
    path.write_text("this is not a database " * 200, encoding="utf-8")
    with pytest.raises(LedgerError, match="not a usable ledger"):
        Ledger(path)


def test_a_path_that_cannot_be_opened_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(LedgerError, match="cannot be opened"):
        Ledger(tmp_path)


def test_unknown_schema_version_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "ledger.sqlite3"
    raw = sqlite3.connect(path)
    raw.execute("PRAGMA user_version = 99")
    raw.close()
    with pytest.raises(LedgerError, match="schema version"):
        Ledger(path)


@pytest.mark.parametrize(
    "overrides",
    [{"seed": -1}, {"kind": ""}, {"family": ""}, {"hypothesis": "H1"}, {"unknown": 1}],
)
def test_run_input_is_validated(overrides: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        make_run(**overrides)


def test_default_code_version_is_stamped(ledger: Ledger) -> None:
    record = ledger.append(make_run(), now=DAY1)
    assert record.code_version.startswith(__version__ + "+")


@settings(deadline=None)
@given(st.lists(st.sampled_from([None, "h1", "h2"]), min_size=1, max_size=12))
def test_any_sequence_of_runs_keeps_the_chain_valid(families: list[str | None]) -> None:
    with Ledger(":memory:") as ledger:
        records = [
            ledger.append(make_run(family=f, config={"i": i}), now=DAY1, code_version="v")
            for i, f in enumerate(families)
        ]
        assert len({r.run_id for r in records}) == len(records)
        assert ledger.verify_chain() == []
        for family in (None, "h1", "h2"):
            assert ledger.trial_count(family) == families.count(family)


def test_code_version_without_git(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(provenance, "_git", lambda args, cwd: None)
    assert current_code_version() == f"{__version__}+unknown"


@pytest.mark.parametrize(("status", "suffix"), [("", ""), (" M file.py", ".dirty")])
def test_code_version_with_git(monkeypatch: pytest.MonkeyPatch, status: str, suffix: str) -> None:
    def fake(args: list[str], cwd: Path) -> str | None:
        return "abc123def456" if args[0] == "rev-parse" else status

    monkeypatch.setattr(provenance, "_git", fake)
    assert current_code_version() == f"{__version__}+gabc123def456{suffix}"


def test_git_helper_returns_none_when_git_is_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*args: object, **kwargs: object) -> object:
        raise FileNotFoundError

    monkeypatch.setattr(subprocess, "run", boom)
    assert provenance._git(["status"], Path()) is None


def test_git_helper_returns_none_on_failure(tmp_path: Path) -> None:
    assert provenance._git(["rev-parse", "--no-such-flag-xyz"], tmp_path) is None


def test_failed_append_rolls_back_and_leaves_the_ledger_usable(
    ledger: Ledger, monkeypatch: pytest.MonkeyPatch
) -> None:
    def explode(row: dict[str, object]) -> dict[str, object]:
        raise RuntimeError("simulated failure")

    with monkeypatch.context() as patch:
        patch.setattr(ledger_store, "_record_body", explode)
        with pytest.raises(RuntimeError, match="simulated"):
            ledger.append(make_run(), now=DAY1)
    assert len(ledger) == 0
    assert ledger.append(make_run(), now=DAY1).run_id == "r-20261207-0001"
    assert ledger.verify_chain() == []


@pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")
def test_git_helper_returns_output_on_success(tmp_path: Path) -> None:
    assert (provenance._git(["--version"], tmp_path) or "").startswith("git version")
