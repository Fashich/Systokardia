"""Tests for copying a ledger to a new path (ADR 0007, default ledger in the data home)."""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from systokardia.core import LedgerError, file_hash
from systokardia.ledger import Ledger, RunInput, copy_ledger
from systokardia.ledger import store as ledger_store
from test_ledger_registry import build_v1_ledger

DAY1 = datetime(2026, 12, 8, 9, 0, tzinfo=UTC)


def make_run(window: int) -> RunInput:
    return RunInput(
        kind="ecg", run_kind="exploration", config={"window": window}, seed=1, result={}
    )


def build_ledger(path: Path, count: int = 3) -> None:
    with Ledger(path) as ledger:
        for index in range(count):
            ledger.append(make_run(index), now=DAY1, code_version="v")


def _user_version(path: Path) -> int:
    raw = sqlite3.connect(path)
    try:
        return int(raw.execute("PRAGMA user_version").fetchone()[0])
    finally:
        raw.close()


def test_copy_keeps_every_record_and_leaves_the_source_untouched(tmp_path: Path) -> None:
    source, target = tmp_path / "old" / "ledger.sqlite3", tmp_path / "home" / "ledger.sqlite"
    source.parent.mkdir()
    build_ledger(source)
    before = file_hash(source)
    assert copy_ledger(source, target) == 3
    assert file_hash(source) == before
    with Ledger(source) as old, Ledger(target) as new:
        assert new.list_runs() == old.list_runs()
        assert new.verify_chain() == []
    assert sorted(p.name for p in target.parent.iterdir()) == ["ledger.sqlite"]


def test_an_old_schema_is_upgraded_in_the_copy_only(tmp_path: Path) -> None:
    source, target = tmp_path / "old.sqlite3", tmp_path / "new.sqlite"
    hashes = build_v1_ledger(source, 2)
    before = file_hash(source)
    assert copy_ledger(source, target) == 2
    assert file_hash(source) == before
    assert _user_version(source) == 1
    assert _user_version(target) == ledger_store.SCHEMA_VERSION
    with Ledger(target) as new:
        assert [r.record_hash for r in new.list_runs()] == hashes


def test_an_existing_target_is_never_replaced(tmp_path: Path) -> None:
    source, target = tmp_path / "old.sqlite3", tmp_path / "new.sqlite"
    build_ledger(source)
    build_ledger(target, 1)
    before = file_hash(target)
    with pytest.raises(LedgerError, match="already exists"):
        copy_ledger(source, target)
    assert file_hash(target) == before


def test_a_missing_source_is_refused(tmp_path: Path) -> None:
    with pytest.raises(LedgerError, match="no ledger at"):
        copy_ledger(tmp_path / "none.sqlite3", tmp_path / "new.sqlite")
    assert not (tmp_path / "new.sqlite").exists()


def test_a_source_that_does_not_verify_is_not_copied(tmp_path: Path) -> None:
    source, target = tmp_path / "old.sqlite3", tmp_path / "new.sqlite"
    build_ledger(source)
    raw = sqlite3.connect(source, isolation_level=None)
    try:
        raw.execute("DROP TRIGGER runs_no_update")
        raw.execute("UPDATE runs SET seed = 99 WHERE seq = 2")
    finally:
        raw.close()
    with pytest.raises(LedgerError, match="does not verify"):
        copy_ledger(source, target)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["old.sqlite3"]


def test_a_file_that_is_not_a_ledger_is_refused(tmp_path: Path) -> None:
    source, target = tmp_path / "old.sqlite3", tmp_path / "new.sqlite"
    source.write_bytes(b"not a database (test)")
    with pytest.raises(LedgerError):
        copy_ledger(source, target)
    assert not target.exists()


def test_without_hard_links_the_copy_is_still_placed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_links(_src: Any, _dst: Any) -> None:
        raise OSError("hard links not supported (test)")

    monkeypatch.setattr("os.link", no_links)
    source, target = tmp_path / "old.sqlite3", tmp_path / "new.sqlite"
    build_ledger(source)
    assert copy_ledger(source, target) == 3
    with pytest.raises(LedgerError, match="already exists"):
        copy_ledger(source, target)


def test_record_count_covers_every_record_type(tmp_path: Path) -> None:
    path = tmp_path / "ledger.sqlite3"
    build_ledger(path, 2)
    with Ledger(path) as ledger:
        assert ledger.record_count() == 2
