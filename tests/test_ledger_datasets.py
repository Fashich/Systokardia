"""Tests for dataset records in the ledger and the schema version 4 migration (ADR 0007)."""

from __future__ import annotations

import contextlib
import sqlite3
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from conftest import MakeRegistration
from systokardia.core import LedgerError
from systokardia.ledger import DatasetInput, Ledger, RunInput
from systokardia.ledger import store as ledger_store

DAY1 = datetime(2026, 12, 7, 9, 30, 5, tzinfo=UTC)


def dataset_input(**overrides: Any) -> DatasetInput:
    """A dataset record built from test values only."""
    data: dict[str, Any] = {
        "provider": "testprov",
        "symbol": "TESTSYM",
        "dataset": "trades",
        "period": "2025-01",
        "source_hashes": {"test-source.zip": "ef" * 32},
        "file_hash": "aa" * 32,
        "content_hash": "bb" * 32,
        "row_count": 3,
        "table_schema": {"name": "test", "columns": []},
        "normalization_version": 1,
        "report": {"rows": 3},
    }
    data.update(overrides)
    return DatasetInput.model_validate(data)


def make_run() -> RunInput:
    return RunInput(kind="ecg", run_kind="exploration", config={"w": 1}, seed=1, result={})


@pytest.fixture
def ledger(tmp_path: Path) -> Iterator[Ledger]:
    with Ledger(tmp_path / "ledger.sqlite3") as handle:
        yield handle


def test_record_dataset_links_into_the_chain(ledger: Ledger) -> None:
    run = ledger.append(make_run(), now=DAY1, code_version="v")
    record = ledger.record_dataset(dataset_input(), now=DAY1)
    assert record.dataset_id == "ds-20261207-0001"
    assert record.created_at == "2026-12-07T09:30:05Z"
    assert record.prev_hash == run.record_hash
    assert record.model_dump(include=set(DatasetInput.model_fields)) == dataset_input().model_dump()
    later = ledger.append(make_run(), now=DAY1, code_version="v")
    assert later.prev_hash == record.record_hash
    assert ledger.verify_chain() == []


def test_dataset_ids_count_per_day_and_records_persist(tmp_path: Path) -> None:
    path = tmp_path / "ledger.sqlite3"
    with Ledger(path) as ledger:
        first = ledger.record_dataset(dataset_input(), now=DAY1)
        second = ledger.record_dataset(dataset_input(period="2025-02"), now=DAY1)
    assert second.dataset_id == "ds-20261207-0002"
    with Ledger(path) as reopened:
        assert reopened.list_datasets() == [first, second]
        assert reopened.get_dataset(second.dataset_id) == second


def test_unknown_dataset_raises(ledger: Ledger) -> None:
    with pytest.raises(LedgerError, match="no dataset with id ds-1"):
        ledger.get_dataset("ds-1")


@pytest.mark.parametrize(
    "overrides",
    [
        {"provider": "../x"},
        {"symbol": ""},
        {"dataset": "a b"},
        {"period": "2025-13"},
        {"file_hash": "short"},
        {"content_hash": "G" * 64},
        {"source_hashes": {"x.zip": "nope"}},
        {"source_hashes": {"": "ab" * 32}},
        {"row_count": -1},
        {"normalization_version": 0},
        {"extra": 1},
    ],
)
def test_dataset_input_is_validated(overrides: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        dataset_input(**overrides)


def test_dataset_hashes_are_stored_lowercase() -> None:
    record = dataset_input(file_hash="AA" * 32, source_hashes={"x.zip": "EF" * 32})
    assert record.file_hash == "aa" * 32
    assert record.source_hashes == {"x.zip": "ef" * 32}


def test_database_refuses_update_and_delete_on_datasets(tmp_path: Path) -> None:
    path = tmp_path / "ledger.sqlite3"
    with Ledger(path) as ledger:
        ledger.record_dataset(dataset_input(), now=DAY1)
    raw = sqlite3.connect(path)
    try:
        with pytest.raises(sqlite3.DatabaseError, match="append-only"):
            raw.execute("UPDATE datasets SET row_count = 4")
        with pytest.raises(sqlite3.DatabaseError, match="append-only"):
            raw.execute("DELETE FROM datasets")
        with pytest.raises(sqlite3.DatabaseError, match="append-only"):
            raw.execute("DELETE FROM chain")
    finally:
        raw.close()


def _tamper(path: Path, statement: str) -> None:
    raw = sqlite3.connect(path, isolation_level=None)
    try:
        raw.execute("DROP TRIGGER datasets_no_update")
        raw.execute("DROP TRIGGER datasets_no_delete")
        raw.execute(statement)
    finally:
        raw.close()


@pytest.mark.parametrize(
    ("statement", "expected"),
    [
        ("UPDATE datasets SET row_count = 4", "record hash"),
        ("UPDATE datasets SET content_hash = '" + "cc" * 32 + "'", "record hash"),
        ("UPDATE datasets SET manifest_json = replace(manifest_json, 'ef', 'ee')", "record hash"),
        ("DELETE FROM datasets", "record is missing"),
    ],
)
def test_verify_chain_detects_dataset_tampering(
    tmp_path: Path, statement: str, expected: str
) -> None:
    path = tmp_path / "ledger.sqlite3"
    with Ledger(path) as ledger:
        ledger.record_dataset(dataset_input(), now=DAY1)
    _tamper(path, statement)
    with Ledger(path) as ledger:
        problems = ledger.verify_chain()
    assert any("dataset ds-20261207-0001" in p and expected in p for p in problems), problems


# Migration from schema version 3 -------------------------------------------------------------


def _build_v3_ledger(
    path: Path, monkeypatch: pytest.MonkeyPatch, make_registration: MakeRegistration
) -> None:
    """Write a version 3 ledger (P1-02 schema) with a run and a registration."""
    with monkeypatch.context() as patch:
        patch.setattr(ledger_store, "SCHEMA_VERSION", 3)
        patch.setattr(
            ledger_store,
            "_MIGRATIONS",
            tuple(step for step in ledger_store._MIGRATIONS if step[0] <= 3),
        )
        with Ledger(path) as ledger:
            ledger.append(make_run(), now=DAY1, code_version="v")
            ledger.register(make_registration(), now=DAY1)


def _dump(path: Path, sql: str) -> list[tuple[Any, ...]]:
    raw = sqlite3.connect(path)
    try:
        return [tuple(row) for row in raw.execute(sql)]
    finally:
        raw.close()


CHAIN = "SELECT pos, record_type, record_id, record_hash FROM chain ORDER BY pos"
SCHEMA_SQL = (
    "SELECT type, name, sql FROM sqlite_master WHERE name NOT LIKE 'sqlite_%' ORDER BY name"
)


def test_version_3_ledger_is_migrated_without_rewriting_the_chain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, make_registration: MakeRegistration
) -> None:
    path = tmp_path / "ledger.sqlite3"
    _build_v3_ledger(path, monkeypatch, make_registration)
    assert _dump(path, "PRAGMA user_version") == [(3,)]
    chain = _dump(path, CHAIN)
    with Ledger(path) as ledger:
        assert ledger.verify_chain() == []
        record = ledger.record_dataset(dataset_input(), now=DAY1)
        assert record.prev_hash == chain[-1][3]
        run = ledger.append(make_run(), now=DAY1, code_version="v")
        assert run.prev_hash == record.record_hash
        assert ledger.verify_chain() == []
    assert _dump(path, "PRAGMA user_version") == [(ledger_store.SCHEMA_VERSION,)] == [(4,)]
    assert _dump(path, CHAIN)[: len(chain)] == chain
    assert [row[0] for row in _dump(path, CHAIN)] == list(range(1, len(chain) + 3))


def test_migrated_and_fresh_ledgers_have_the_same_schema(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, make_registration: MakeRegistration
) -> None:
    migrated = tmp_path / "migrated.sqlite3"
    _build_v3_ledger(migrated, monkeypatch, make_registration)
    Ledger(migrated).close()
    fresh = tmp_path / "fresh.sqlite3"
    Ledger(fresh).close()
    assert _dump(migrated, SCHEMA_SQL) == _dump(fresh, SCHEMA_SQL)


def test_migrated_chain_still_refuses_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, make_registration: MakeRegistration
) -> None:
    path = tmp_path / "ledger.sqlite3"
    _build_v3_ledger(path, monkeypatch, make_registration)
    Ledger(path).close()
    raw = sqlite3.connect(path)
    try:
        for statement in ("UPDATE chain SET record_id = record_id", "DELETE FROM chain"):
            with pytest.raises(sqlite3.DatabaseError, match="append-only"):
                raw.execute(statement)
        with pytest.raises(sqlite3.IntegrityError, match="CHECK"):
            raw.execute(
                "INSERT INTO chain (record_type, record_id, record_hash) VALUES ('x', 'y', 'z')"
            )
    finally:
        raw.close()


def test_failed_version_4_migration_leaves_version_3_untouched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, make_registration: MakeRegistration
) -> None:
    path = tmp_path / "ledger.sqlite3"
    _build_v3_ledger(path, monkeypatch, make_registration)
    chain = _dump(path, CHAIN)
    schema = _dump(path, SCHEMA_SQL)
    monkeypatch.setattr(ledger_store, "_SCHEMA_V4", ledger_store._SCHEMA_V4 + "\nNOT SQL;")
    with pytest.raises(LedgerError, match="not a usable ledger"):
        Ledger(path)
    assert _dump(path, "PRAGMA user_version") == [(3,)]
    assert _dump(path, CHAIN) == chain
    assert _dump(path, SCHEMA_SQL) == schema


def test_unreadable_manifest_is_reported(tmp_path: Path) -> None:
    path = tmp_path / "ledger.sqlite3"
    with Ledger(path) as ledger:
        ledger.record_dataset(dataset_input(), now=DAY1)
    _tamper(path, "UPDATE datasets SET manifest_json = '{}'")
    with Ledger(path) as ledger:
        with pytest.raises(LedgerError, match="ds-20261207-0001 has an unreadable manifest"):
            ledger.list_datasets()
        assert any("record hash" in p for p in ledger.verify_chain())


# Repeated records (ADR 0007 clarifications) --------------------------------------------------

DAY2 = datetime(2026, 12, 8, 7, 0, 0, tzinfo=UTC)


def _chain_length(path: Path) -> int:
    return int(_dump(path, "SELECT COUNT(*) FROM chain")[0][0])


def test_an_identical_record_is_not_appended_again(tmp_path: Path) -> None:
    path = tmp_path / "ledger.sqlite3"
    with Ledger(path) as ledger:
        first = ledger.record_dataset(dataset_input(), now=DAY1)
        length = _chain_length(path)
        again = ledger.record_dataset(dataset_input(), now=DAY2)
        assert again == first
        assert ledger.list_datasets() == [first]
        assert _chain_length(path) == length
        assert ledger.verify_chain() == []


@pytest.mark.parametrize(
    "overrides",
    [
        {"content_hash": "cc" * 32},
        {"file_hash": "dd" * 32},
        {"row_count": 4},
        {"normalization_version": 2},
        {"source_hashes": {"test-source.zip": "ee" * 32}},
        {"report": {"rows": 3, "out_of_order": 1}},
    ],
)
def test_a_record_that_differs_in_any_field_is_appended(
    tmp_path: Path, overrides: dict[str, Any]
) -> None:
    path = tmp_path / "ledger.sqlite3"
    with Ledger(path) as ledger:
        first = ledger.record_dataset(dataset_input(), now=DAY1)
        second = ledger.record_dataset(dataset_input(**overrides), now=DAY2)
        assert second.dataset_id == "ds-20261208-0001"
        assert second.prev_hash == first.record_hash
        assert ledger.list_datasets() == [first, second]
        assert ledger.verify_chain() == []


def test_an_identical_record_after_a_different_one_is_not_appended(tmp_path: Path) -> None:
    path = tmp_path / "ledger.sqlite3"
    with Ledger(path) as ledger:
        first = ledger.record_dataset(dataset_input(), now=DAY1)
        changed = ledger.record_dataset(dataset_input(content_hash="cc" * 32), now=DAY1)
        assert ledger.record_dataset(dataset_input(), now=DAY2) == first
        assert ledger.list_datasets() == [first, changed]


def _stored_manifest(path: Path, dataset_id: str) -> str:
    with contextlib.closing(sqlite3.connect(path)) as conn:
        row = conn.execute(
            "SELECT manifest_json FROM datasets WHERE dataset_id = ?", (dataset_id,)
        ).fetchone()
    return str(row[0])


def test_provenance_is_stored_and_read_back(tmp_path: Path) -> None:
    provenance = {"terms": {"version": "0.1"}, "access_date": "2026-12-08"}
    with Ledger(tmp_path / "l.sqlite") as handle:
        record = handle.record_dataset(dataset_input(provenance=provenance), now=DAY1)
        assert handle.get_dataset(record.dataset_id).provenance == provenance
        assert handle.verify_chain() == []
    assert '"provenance"' in _stored_manifest(tmp_path / "l.sqlite", record.dataset_id)


def test_records_without_provenance_keep_their_earlier_bytes(tmp_path: Path) -> None:
    with Ledger(tmp_path / "l.sqlite") as handle:
        record = handle.record_dataset(dataset_input(), now=DAY1)
    stored = _stored_manifest(tmp_path / "l.sqlite", record.dataset_id)
    assert "provenance" not in stored
    assert record.provenance == {}


def test_provenance_counts_as_a_stated_field(tmp_path: Path) -> None:
    with Ledger(tmp_path / "l.sqlite") as handle:
        first = handle.record_dataset(dataset_input(provenance={"a": 1}), now=DAY1)
        again = handle.record_dataset(dataset_input(provenance={"a": 1}), now=DAY1)
        other = handle.record_dataset(dataset_input(provenance={"a": 2}), now=DAY1)
    assert again.dataset_id == first.dataset_id
    assert other.dataset_id != first.dataset_id
