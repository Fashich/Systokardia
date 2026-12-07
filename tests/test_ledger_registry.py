"""Tests for families, registrations, the shared hash chain and the schema migration."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from conftest import MakeRegistration, sample_registration_data
from systokardia.core import LedgerError, canonical_json, config_hash, sha256_hex
from systokardia.ledger import GENESIS_HASH, Ledger, RegistrationInput, RunInput
from systokardia.ledger import store as ledger_store

DAY1 = datetime(2026, 12, 7, 9, 30, 5, tzinfo=UTC)
DAY2 = datetime(2026, 12, 8, 0, 0, 1, tzinfo=UTC)
TABLES = ("runs", "families", "registrations", "chain")
UPDATES = {
    "runs": "UPDATE runs SET seed = seed",
    "families": "UPDATE families SET created_at = created_at",
    "registrations": "UPDATE registrations SET max_trials = max_trials",
    "chain": "UPDATE chain SET record_id = record_id",
}


def make_run(family: str | None = None, kind: str = "ecg", config: object = None) -> RunInput:
    return RunInput(
        kind=kind,
        run_kind="selftest" if kind == "selftest" else "exploration",
        config={"window": 256} if config is None else config,
        seed=7,
        data_hash="d" * 64,
        family=family,
        result={"ok": True},
    )


def registration_for(family: str, supersedes: str | None = None) -> RegistrationInput:
    data = sample_registration_data()
    data.update(family=family, supersedes=supersedes)
    return RegistrationInput.model_validate_json(json.dumps(data))


@pytest.fixture
def ledger(tmp_path: Path) -> Iterator[Ledger]:
    with Ledger(tmp_path / "ledger.sqlite3") as handle:
        yield handle


# Registration records -------------------------------------------------------------------------


def test_register_creates_the_family_and_the_record(
    ledger: Ledger, make_registration: MakeRegistration
) -> None:
    source = make_registration()
    record = ledger.register(source, now=DAY1)
    assert record.registration_id == "reg-20261207-01"
    assert record.created_at == "2026-12-07T09:30:05Z"
    assert record.family == "test-family"
    assert record.supersedes is None
    assert record.max_trials == 6
    assert record.content_hash == config_hash(source.content())
    assert record.hypotheses == source.hypotheses
    assert record.grid == source.grid
    families = ledger.list_families()
    assert [f.family_id for f in families] == ["test-family"]
    assert families[0].prev_hash == GENESIS_HASH
    assert record.prev_hash == families[0].record_hash
    assert ledger.verify_chain() == []


def test_registration_ids_count_per_utc_day(
    ledger: Ledger, make_registration: MakeRegistration
) -> None:
    ids = [
        ledger.register(make_registration(), now=DAY1).registration_id,
        ledger.register(make_registration(family="other"), now=DAY1).registration_id,
        ledger.register(make_registration(supersedes="reg-20261207-01"), now=DAY2).registration_id,
    ]
    assert ids == ["reg-20261207-01", "reg-20261207-02", "reg-20261208-01"]
    assert [f.family_id for f in ledger.list_families()] == ["test-family", "other"]


def test_a_day_holds_at_most_99_registrations(
    ledger: Ledger, make_registration: MakeRegistration, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger.register(make_registration(), now=DAY1)
    monkeypatch.setattr(ledger_store, "MAX_REGISTRATIONS_PER_DAY", 1)
    with pytest.raises(LedgerError, match="at most 1 registrations per UTC day"):
        ledger.register(make_registration(family="other"), now=DAY1)
    assert len(ledger.list_registrations()) == 1


def test_supersedes_must_exist(ledger: Ledger, make_registration: MakeRegistration) -> None:
    with pytest.raises(LedgerError, match="unknown registration reg-20261207-01"):
        ledger.register(make_registration(supersedes="reg-20261207-01"), now=DAY1)
    # The failed attempt must not leave its new family behind.
    assert ledger.list_families() == []
    assert ledger.verify_chain() == []


def test_supersedes_must_stay_in_the_family(
    ledger: Ledger, make_registration: MakeRegistration
) -> None:
    first = ledger.register(make_registration(), now=DAY1)
    with pytest.raises(LedgerError, match="belongs to family test-family, not other"):
        ledger.register(
            make_registration(family="other", supersedes=first.registration_id), now=DAY1
        )
    assert [f.family_id for f in ledger.list_families()] == ["test-family"]


def test_amendment_keeps_the_old_record(
    ledger: Ledger, make_registration: MakeRegistration
) -> None:
    first = ledger.register(make_registration(), now=DAY1)
    second = ledger.register(
        make_registration(supersedes=first.registration_id, title="Amended"), now=DAY1
    )
    assert second.supersedes == first.registration_id
    assert ledger.get_registration(first.registration_id) == first
    assert len(ledger.list_families()) == 1
    assert [r.registration_id for r in ledger.list_registrations()] == [
        first.registration_id,
        second.registration_id,
    ]


def test_list_and_get_registrations(ledger: Ledger, make_registration: MakeRegistration) -> None:
    a = ledger.register(make_registration(), now=DAY1)
    b = ledger.register(make_registration(family="other"), now=DAY1)
    assert ledger.list_registrations() == [a, b]
    assert ledger.list_registrations(family="other") == [b]
    assert ledger.list_registrations(family="missing") == []
    assert ledger.get_registration(b.registration_id) == b
    with pytest.raises(LedgerError, match="no registration with id reg-20200101-01"):
        ledger.get_registration("reg-20200101-01")


def test_registrations_persist_across_reopen(
    tmp_path: Path, make_registration: MakeRegistration
) -> None:
    path = tmp_path / "ledger.sqlite3"
    with Ledger(path) as first:
        recorded = first.register(make_registration(), now=DAY1)
    with Ledger(path) as second:
        assert second.list_registrations() == [recorded]
        assert second.verify_chain() == []


def test_family_summaries_show_unreported(
    ledger: Ledger, make_registration: MakeRegistration
) -> None:
    assert ledger.family_summaries() == []
    first = ledger.register(make_registration(), now=DAY1)
    latest = ledger.register(make_registration(supersedes=first.registration_id), now=DAY2)
    ledger.register(make_registration(family="other"), now=DAY2)
    ledger.append(make_run("test-family"), now=DAY2, code_version="v")
    ledger.append(make_run("test-family", kind="selftest"), now=DAY2, code_version="v")
    summaries = {s.family_id: s for s in ledger.family_summaries()}
    assert list(summaries) == ["test-family", "other"]
    main = summaries["test-family"]
    assert main.created_at == "2026-12-07T09:30:05Z"
    assert main.registrations == 2
    assert main.latest_registration == latest.registration_id
    assert main.trials == 1
    assert main.status == "unreported"
    assert summaries["other"].trials == 0
    assert summaries["other"].status == "unreported"


# One chain across record types -----------------------------------------------------------------


def test_runs_and_registrations_share_one_chain(
    ledger: Ledger, make_registration: MakeRegistration
) -> None:
    run1 = ledger.append(make_run(), now=DAY1, code_version="v")
    registration = ledger.register(make_registration(), now=DAY1)
    family = ledger.list_families()[0]
    run2 = ledger.append(make_run(), now=DAY1, code_version="v")
    assert family.prev_hash == run1.record_hash
    assert registration.prev_hash == family.record_hash
    assert run2.prev_hash == registration.record_hash
    assert ledger.verify_chain() == []


@pytest.mark.parametrize("table", TABLES)
def test_database_refuses_update_and_delete_on_every_table(
    tmp_path: Path, make_registration: MakeRegistration, table: str
) -> None:
    path = tmp_path / "ledger.sqlite3"
    with Ledger(path) as ledger:
        ledger.append(make_run(), now=DAY1, code_version="v")
        ledger.register(make_registration(), now=DAY1)
    raw = sqlite3.connect(path)
    try:
        with pytest.raises(sqlite3.DatabaseError, match="append-only"):
            raw.execute(UPDATES[table])
        with pytest.raises(sqlite3.DatabaseError, match="append-only"):
            raw.execute(f"DELETE FROM {table}")  # noqa: S608
    finally:
        raw.close()


def _tamper(path: Path, table: str, statement: str) -> None:
    raw = sqlite3.connect(path, isolation_level=None)
    try:
        raw.execute(f"DROP TRIGGER {table}_no_update")
        raw.execute(f"DROP TRIGGER {table}_no_delete")
        raw.execute(statement)
    finally:
        raw.close()


def _populated(path: Path, make_registration: MakeRegistration) -> None:
    with Ledger(path) as ledger:
        ledger.append(make_run(), now=DAY1, code_version="v")
        ledger.register(make_registration(), now=DAY1)
        ledger.append(make_run(), now=DAY1, code_version="v")


@pytest.mark.parametrize(
    ("table", "statement", "expected"),
    [
        (
            "registrations",
            "UPDATE registrations SET content_json = replace(content_json, 'TEST', 'XXXX')",
            ("registration reg-20261207-01", "content hash"),
        ),
        (
            "registrations",
            "UPDATE registrations SET max_trials = 1",
            ("registration reg-20261207-01", "record hash"),
        ),
        (
            "registrations",
            "UPDATE registrations SET created_at = '2026-01-01T00:00:00Z'",
            ("registration reg-20261207-01", "record hash"),
        ),
        (
            "registrations",
            "DELETE FROM registrations",
            ("registration reg-20261207-01", "record is missing"),
        ),
        ("families", "DELETE FROM families", ("family test-family", "record is missing")),
        (
            "families",
            "UPDATE families SET family_id = 'renamed'",
            ("family renamed", "not in the hash chain"),
        ),
        ("chain", "DELETE FROM chain WHERE pos = 3", ("registration", "not in the hash chain")),
        (
            "chain",
            "UPDATE chain SET record_hash = 'x' WHERE pos = 2",
            ("chain position 2", "does not match the record"),
        ),
    ],
)
def test_verify_chain_detects_tampering(
    tmp_path: Path,
    make_registration: MakeRegistration,
    table: str,
    statement: str,
    expected: tuple[str, str],
) -> None:
    path = tmp_path / "ledger.sqlite3"
    _populated(path, make_registration)
    _tamper(path, table, statement)
    with Ledger(path) as ledger:
        problems = ledger.verify_chain()
    assert any(all(part in p for part in expected) for p in problems), problems


def test_unreadable_registration_content_is_reported(
    tmp_path: Path, make_registration: MakeRegistration
) -> None:
    path = tmp_path / "ledger.sqlite3"
    _populated(path, make_registration)
    _tamper(path, "registrations", "UPDATE registrations SET content_json = '{}'")
    with Ledger(path) as ledger:
        with pytest.raises(LedgerError, match="reg-20261207-01 has unreadable content"):
            ledger.list_registrations()
        assert any("content hash" in p for p in ledger.verify_chain())


def test_deleting_a_chain_entry_breaks_the_next_link(
    tmp_path: Path, make_registration: MakeRegistration
) -> None:
    path = tmp_path / "ledger.sqlite3"
    _populated(path, make_registration)
    _tamper(path, "chain", "DELETE FROM chain WHERE pos = 3")
    with Ledger(path) as ledger:
        problems = ledger.verify_chain()
    assert any("seq 2" in p and "previous hash" in p for p in problems), problems


# Migration from schema version 1 ---------------------------------------------------------------

# The version 1 schema exactly as released, kept here to build old ledgers for the migration test.
V1_SCHEMA = """
CREATE TABLE runs (
    seq          INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id       TEXT    NOT NULL UNIQUE,
    kind         TEXT    NOT NULL,
    created_at   TEXT    NOT NULL,
    config_hash  TEXT    NOT NULL,
    config_json  TEXT    NOT NULL,
    data_hash    TEXT,
    seed         INTEGER NOT NULL,
    hypothesis   TEXT,
    status       TEXT    NOT NULL,
    trials       INTEGER NOT NULL,
    code_version TEXT    NOT NULL,
    result_hash  TEXT    NOT NULL,
    metrics_json TEXT    NOT NULL,
    prev_hash    TEXT    NOT NULL,
    record_hash  TEXT    NOT NULL UNIQUE
);
CREATE TRIGGER runs_no_update BEFORE UPDATE ON runs
BEGIN SELECT RAISE(ABORT, 'ledger is append-only'); END;
CREATE TRIGGER runs_no_delete BEFORE DELETE ON runs
BEGIN SELECT RAISE(ABORT, 'ledger is append-only'); END;
PRAGMA user_version = 1;
"""


def build_v1_ledger(path: Path, count: int, hypothesis: str | None = None) -> list[str]:
    """Write a version 1 ledger with ``count`` chained runs and return their record hashes."""
    raw = sqlite3.connect(path, isolation_level=None)
    hashes: list[str] = []
    prev = GENESIS_HASH
    config_json = canonical_json({"window": 256})
    try:
        raw.executescript(V1_SCHEMA)
        for index in range(1, count + 1):
            row: dict[str, object] = {
                "run_id": f"r-20261207-{index:04d}",
                "kind": "ecg",
                "created_at": "2026-12-07T09:30:05Z",
                "config_hash": sha256_hex(config_json.encode("ascii")),
                "config_json": config_json,
                "data_hash": None,
                "seed": 7,
                "hypothesis": hypothesis,
                "status": "registered" if hypothesis else "exploratory",
                "trials": index,
                "code_version": "v1",
                "result_hash": config_hash({"ok": True}),
                "metrics_json": "{}",
                "prev_hash": prev,
            }
            row["record_hash"] = config_hash(ledger_store._record_body(row))
            columns = ", ".join(row)
            marks = ", ".join("?" for _ in row)
            raw.execute(f"INSERT INTO runs ({columns}) VALUES ({marks})", tuple(row.values()))  # noqa: S608
            prev = str(row["record_hash"])
            hashes.append(prev)
    finally:
        raw.close()
    return hashes


def _user_version(path: Path) -> int:
    raw = sqlite3.connect(path)
    try:
        return int(raw.execute("PRAGMA user_version").fetchone()[0])
    finally:
        raw.close()


def test_version_1_ledger_is_migrated_without_rewriting_runs(
    tmp_path: Path, make_registration: MakeRegistration
) -> None:
    path = tmp_path / "ledger.sqlite3"
    hashes = build_v1_ledger(path, 3)
    with Ledger(path) as ledger:
        assert [r.record_hash for r in ledger.list_runs()] == hashes
        assert ledger.verify_chain() == []
        registration = ledger.register(make_registration(), now=DAY1)
        assert ledger.list_families()[0].prev_hash == hashes[-1]
        run = ledger.append(make_run(), now=DAY1, code_version="v")
        assert run.prev_hash == registration.record_hash
        assert run.run_id == "r-20261207-0004"
        assert ledger.verify_chain() == []
    assert _user_version(path) == ledger_store.SCHEMA_VERSION == 4
    with Ledger(path) as reopened:
        assert len(reopened) == 4
        assert reopened.verify_chain() == []


def build_v2_ledger(path: Path, count: int, hypothesis: str | None = None) -> list[str]:
    """Write a version 2 ledger (P1-01 schema) holding ``count`` legacy runs."""
    hashes = build_v1_ledger(path, count, hypothesis)
    raw = sqlite3.connect(path, isolation_level=None)
    try:
        raw.executescript(
            "BEGIN;"
            + ledger_store._SCHEMA_V2
            + ledger_store._BACKFILL_CHAIN
            + "PRAGMA user_version = 2;COMMIT;"
        )
    finally:
        raw.close()
    return hashes


@pytest.mark.parametrize("builder", [build_v1_ledger, build_v2_ledger])
def test_legacy_runs_keep_their_hashes_and_their_counts(tmp_path: Path, builder: Any) -> None:
    path = tmp_path / "ledger.sqlite3"
    hashes = builder(path, 2, "legacy-fam")
    with Ledger(path) as ledger:
        legacy = ledger.list_runs()
        assert [r.record_hash for r in legacy] == hashes
        assert [r.record_version for r in legacy] == [1, 1]
        assert legacy[1].family == "legacy-fam"
        assert legacy[1].hypothesis == "legacy-fam"
        assert legacy[1].run_kind == "exploration"
        assert (legacy[1].counted, legacy[1].trial_index) == (True, 2)
        assert ledger.trial_count("legacy-fam") == 2
        new = ledger.append(
            make_run("legacy-fam", config={"window": 512}), now=DAY1, code_version="v"
        )
        assert (new.record_version, new.trial_index, new.trials) == (2, 3, 3)
        assert new.hypothesis is None
        assert ledger.verify_chain() == []
    assert _user_version(path) == ledger_store.SCHEMA_VERSION


def test_legacy_selftest_runs_read_as_uncounted(tmp_path: Path) -> None:
    path = tmp_path / "ledger.sqlite3"
    build_v1_ledger(path, 1)
    raw = sqlite3.connect(path, isolation_level=None)
    try:
        raw.execute("DROP TRIGGER runs_no_update")
        raw.execute("UPDATE runs SET kind = 'selftest'")
    finally:
        raw.close()
    with Ledger(path) as ledger:
        record = ledger.list_runs()[0]
    assert (record.run_kind, record.counted, record.trial_index) == ("selftest", False, None)


def test_empty_version_1_ledger_is_migrated(tmp_path: Path) -> None:
    path = tmp_path / "ledger.sqlite3"
    build_v1_ledger(path, 0)
    with Ledger(path) as ledger:
        assert ledger.verify_chain() == []
        assert ledger.append(make_run(), now=DAY1, code_version="v").prev_hash == GENESIS_HASH


def test_failed_migration_leaves_version_1_untouched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "ledger.sqlite3"
    hashes = build_v1_ledger(path, 2)
    monkeypatch.setattr(ledger_store, "_SCHEMA_V2", ledger_store._SCHEMA_V2 + "\nNOT SQL;")
    with pytest.raises(LedgerError, match="not a usable ledger"):
        Ledger(path)
    assert _user_version(path) == 1
    raw = sqlite3.connect(path)
    try:
        tables = {r[0] for r in raw.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        stored = [r[0] for r in raw.execute("SELECT record_hash FROM runs ORDER BY seq")]
    finally:
        raw.close()
    assert "registrations" not in tables
    assert stored == hashes


# Properties -----------------------------------------------------------------------------------

OPERATIONS = st.lists(
    st.sampled_from(["run", "selftest", "register-a", "register-b", "amend-a"]),
    min_size=1,
    max_size=10,
)


@settings(deadline=None)
@given(OPERATIONS)
def test_any_interleaving_keeps_one_valid_append_only_chain(operations: list[str]) -> None:
    with Ledger(":memory:") as ledger:
        latest: dict[str, str] = {}
        for index, op in enumerate(operations):
            if op in ("run", "selftest"):
                kind = "ecg" if op == "run" else op
                ledger.append(
                    make_run("fam-a", kind=kind, config={"i": index}), now=DAY1, code_version="v"
                )
            elif op == "amend-a" and "fam-a" not in latest:
                continue
            else:
                # The supersedes chain stays linear: always amend the latest registration.
                family = "fam-b" if op == "register-b" else "fam-a"
                latest[family] = ledger.register(
                    registration_for(family, latest.get(family)), now=DAY1
                ).registration_id
        assert ledger.verify_chain() == []
        assert sorted(f.family_id for f in ledger.list_families()) == sorted(latest)
        conn = ledger._conn
        sizes = {t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in TABLES}  # noqa: S608
        assert sizes["chain"] == sizes["runs"] + sizes["families"] + sizes["registrations"]
        # Row triggers fire only when a row is touched, so empty tables are skipped.
        for table in (t for t in TABLES if sizes[t]):
            with pytest.raises(sqlite3.DatabaseError, match="append-only"):
                conn.execute(UPDATES[table])
            with pytest.raises(sqlite3.DatabaseError, match="append-only"):
                conn.execute(f"DELETE FROM {table}")  # noqa: S608
        assert {t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in TABLES} == (  # noqa: S608
            sizes
        )
        assert ledger.trial_count("fam-a") == operations.count("run")
