"""Append-only SQLite ledger with a hash chain. See ADR 0001, ADR 0002 and ADR 0006.

Runs, families and registrations live in their own tables, and every record of any type is
linked into one hash chain whose order is kept in the ``chain`` table. A registration therefore
proves its position relative to the runs around it.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType
from typing import Any

from pydantic import ValidationError

from systokardia.core.errors import LedgerError
from systokardia.core.hashing import canonical_json, config_hash, sha256_hex
from systokardia.ledger.models import UNCOUNTED_KINDS, RunInput, RunRecord
from systokardia.ledger.provenance import current_code_version
from systokardia.ledger.registration import (
    Family,
    FamilySummary,
    Registration,
    RegistrationInput,
)

GENESIS_HASH = "0" * 64
SCHEMA_VERSION = 2
#: The registration id keeps two digits for the per-day sequence (ADR 0006 section 3).
MAX_REGISTRATIONS_PER_DAY = 99
_MEMORY = ":memory:"

# Version 1: runs only. Kept verbatim so a fresh ledger and a migrated one end up identical.
_SCHEMA_V1 = """
CREATE TABLE IF NOT EXISTS runs (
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
CREATE TRIGGER IF NOT EXISTS runs_no_update BEFORE UPDATE ON runs
BEGIN SELECT RAISE(ABORT, 'ledger is append-only'); END;
CREATE TRIGGER IF NOT EXISTS runs_no_delete BEFORE DELETE ON runs
BEGIN SELECT RAISE(ABORT, 'ledger is append-only'); END;
"""

# Version 2 adds families, registrations and the chain order shared by every record type.
_SCHEMA_V2 = """
CREATE TABLE IF NOT EXISTS chain (
    pos          INTEGER PRIMARY KEY AUTOINCREMENT,
    record_type  TEXT    NOT NULL CHECK (record_type IN ('run', 'family', 'registration')),
    record_id    TEXT    NOT NULL,
    record_hash  TEXT    NOT NULL UNIQUE,
    UNIQUE (record_type, record_id)
);
CREATE TABLE IF NOT EXISTS families (
    seq          INTEGER PRIMARY KEY AUTOINCREMENT,
    family_id    TEXT    NOT NULL UNIQUE,
    created_at   TEXT    NOT NULL,
    prev_hash    TEXT    NOT NULL,
    record_hash  TEXT    NOT NULL UNIQUE
);
CREATE TABLE IF NOT EXISTS registrations (
    seq             INTEGER PRIMARY KEY AUTOINCREMENT,
    registration_id TEXT    NOT NULL UNIQUE,
    family          TEXT    NOT NULL,
    created_at      TEXT    NOT NULL,
    supersedes      TEXT,
    content_json    TEXT    NOT NULL,
    content_hash    TEXT    NOT NULL,
    max_trials      INTEGER NOT NULL,
    prev_hash       TEXT    NOT NULL,
    record_hash     TEXT    NOT NULL UNIQUE
);
CREATE INDEX IF NOT EXISTS registrations_family ON registrations (family);
CREATE TRIGGER IF NOT EXISTS chain_no_update BEFORE UPDATE ON chain
BEGIN SELECT RAISE(ABORT, 'ledger is append-only'); END;
CREATE TRIGGER IF NOT EXISTS chain_no_delete BEFORE DELETE ON chain
BEGIN SELECT RAISE(ABORT, 'ledger is append-only'); END;
CREATE TRIGGER IF NOT EXISTS families_no_update BEFORE UPDATE ON families
BEGIN SELECT RAISE(ABORT, 'ledger is append-only'); END;
CREATE TRIGGER IF NOT EXISTS families_no_delete BEFORE DELETE ON families
BEGIN SELECT RAISE(ABORT, 'ledger is append-only'); END;
CREATE TRIGGER IF NOT EXISTS registrations_no_update BEFORE UPDATE ON registrations
BEGIN SELECT RAISE(ABORT, 'ledger is append-only'); END;
CREATE TRIGGER IF NOT EXISTS registrations_no_delete BEFORE DELETE ON registrations
BEGIN SELECT RAISE(ABORT, 'ledger is append-only'); END;
"""

# Version 1 runs already form a chain in ``seq`` order, so the migration only appends their
# positions. No existing row is rewritten (ADR 0001).
_BACKFILL_CHAIN = """
INSERT INTO chain (record_type, record_id, record_hash)
SELECT 'run', run_id, record_hash FROM runs
WHERE run_id NOT IN (SELECT record_id FROM chain WHERE record_type = 'run')
ORDER BY seq;
"""

_COLUMN_NAMES = (
    "run_id",
    "kind",
    "created_at",
    "config_hash",
    "config_json",
    "data_hash",
    "seed",
    "hypothesis",
    "status",
    "trials",
    "code_version",
    "result_hash",
    "metrics_json",
    "prev_hash",
    "record_hash",
)
_COLUMNS = ", ".join(_COLUMN_NAMES)

# Every statement below is assembled from the module constants above, never from caller input.
_MARKS = ",".join("?" for _ in _COLUMN_NAMES)
_UNCOUNTED_MARKS = ",".join("?" for _ in UNCOUNTED_KINDS)
_SQL_INSERT = f"INSERT INTO runs ({_COLUMNS}) VALUES ({_MARKS})"  # noqa: S608
_SQL_GET = f"SELECT {_COLUMNS} FROM runs WHERE run_id = ?"  # noqa: S608
_SQL_LIST = f"SELECT {_COLUMNS} FROM runs ORDER BY seq"  # noqa: S608
_SQL_LIST_NEWEST = f"SELECT {_COLUMNS} FROM runs ORDER BY seq DESC LIMIT ?"  # noqa: S608
_SQL_VERIFY = f"SELECT seq, {_COLUMNS} FROM runs ORDER BY seq"  # noqa: S608
_SQL_FAMILY_COUNT = (
    f"SELECT COUNT(*) FROM runs WHERE hypothesis IS ? AND kind NOT IN ({_UNCOUNTED_MARKS})"  # noqa: S608
)
_SQL_LAST_HASH = "SELECT record_hash FROM chain ORDER BY pos DESC LIMIT 1"
_SQL_LINK = "INSERT INTO chain (record_type, record_id, record_hash) VALUES (?, ?, ?)"

_FAMILY_COLUMNS = ("family_id", "created_at", "prev_hash", "record_hash")
_REGISTRATION_COLUMNS = (
    "registration_id",
    "family",
    "created_at",
    "supersedes",
    "content_json",
    "content_hash",
    "max_trials",
    "prev_hash",
    "record_hash",
)
_FAM = ", ".join(_FAMILY_COLUMNS)
_REG = ", ".join(_REGISTRATION_COLUMNS)
_SQL_FAMILY_INSERT = (
    f"INSERT INTO families ({_FAM}) VALUES ({','.join('?' for _ in _FAMILY_COLUMNS)})"  # noqa: S608
)
_SQL_FAMILY_LIST = f"SELECT {_FAM} FROM families ORDER BY seq"  # noqa: S608
_SQL_REG_INSERT = (
    f"INSERT INTO registrations ({_REG}) "  # noqa: S608
    f"VALUES ({','.join('?' for _ in _REGISTRATION_COLUMNS)})"
)
_SQL_REG_GET = f"SELECT {_REG} FROM registrations WHERE registration_id = ?"  # noqa: S608
_SQL_REG_LIST = f"SELECT {_REG} FROM registrations ORDER BY seq"  # noqa: S608
_SQL_REG_LIST_FAMILY = f"SELECT {_REG} FROM registrations WHERE family = ? ORDER BY seq"  # noqa: S608
_SQL_FAMILY_SUMMARY = """
SELECT f.family_id, f.created_at, COUNT(r.seq) AS registrations,
       (SELECT registration_id FROM registrations
        WHERE family = f.family_id ORDER BY seq DESC LIMIT 1) AS latest
FROM families f LEFT JOIN registrations r ON r.family = f.family_id
GROUP BY f.seq ORDER BY f.seq
"""


def _record_body(row: dict[str, Any]) -> dict[str, Any]:
    """Return the fields covered by ``record_hash``."""
    return {
        "run_id": row["run_id"],
        "kind": row["kind"],
        "created_at": row["created_at"],
        "config_hash": row["config_hash"],
        "config_json": row["config_json"],
        "data_hash": row["data_hash"],
        "seed": row["seed"],
        "hypothesis": row["hypothesis"],
        "status": row["status"],
        "trials": row["trials"],
        "code_version": row["code_version"],
        "result_hash": row["result_hash"],
        "metrics": json.loads(row["metrics_json"]),
        "prev_hash": row["prev_hash"],
    }


def _family_body(row: dict[str, Any]) -> dict[str, Any]:
    """Return the fields of a family record covered by ``record_hash``."""
    return {
        "record_type": "family",
        "family_id": row["family_id"],
        "created_at": row["created_at"],
        "prev_hash": row["prev_hash"],
    }


def _registration_body(row: dict[str, Any]) -> dict[str, Any]:
    """Return the fields of a registration record covered by ``record_hash``."""
    return {
        "record_type": "registration",
        "registration_id": row["registration_id"],
        "family": row["family"],
        "created_at": row["created_at"],
        "supersedes": row["supersedes"],
        "content": json.loads(row["content_json"]),
        "content_hash": row["content_hash"],
        "max_trials": row["max_trials"],
        "prev_hash": row["prev_hash"],
    }


def _to_registration(row: sqlite3.Row) -> Registration:
    data = dict(row)
    try:
        content = RegistrationInput.model_validate_json(data.pop("content_json"))
    except ValidationError as exc:
        raise LedgerError(
            f"registration {data['registration_id']} has unreadable content: {exc}"
        ) from exc
    return Registration(
        **data,
        title=content.title,
        hypotheses=content.hypotheses,
        grid=content.grid,
        data_scope=content.data_scope,
        analysis=content.analysis,
    )


def _to_record(row: sqlite3.Row) -> RunRecord:
    data = dict(row)
    data["metrics"] = json.loads(data.pop("metrics_json"))
    return RunRecord(**data)


class Ledger:
    """Append-only record of runs.

    There is no update or delete operation. Database triggers also refuse them, and each record
    carries the hash of its predecessor, so changes to history are detectable by ``verify_chain``.
    """

    def __init__(self, path: Path | str) -> None:
        text = str(path)
        if text != _MEMORY:
            Path(text).expanduser().parent.mkdir(parents=True, exist_ok=True)
            text = str(Path(text).expanduser())
        try:
            conn = sqlite3.connect(text, isolation_level=None)
        except sqlite3.Error as exc:
            raise LedgerError(f"{path} cannot be opened: {exc}") from exc
        self._conn = conn
        try:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA busy_timeout = 5000")
            version = conn.execute("PRAGMA user_version").fetchone()[0]
            if version not in (0, 1, SCHEMA_VERSION):
                raise LedgerError(f"unsupported ledger schema version {version}")
            if version != SCHEMA_VERSION:
                # Creation and migration from version 1 run as one transaction: all or nothing.
                conn.executescript(
                    "BEGIN IMMEDIATE;"
                    + _SCHEMA_V1
                    + _SCHEMA_V2
                    + _BACKFILL_CHAIN
                    + f"PRAGMA user_version = {SCHEMA_VERSION};COMMIT;"
                )
        except Exception as exc:
            conn.close()
            if isinstance(exc, sqlite3.DatabaseError):
                raise LedgerError(f"{path} is not a usable ledger: {exc}") from exc
            raise

    def __enter__(self) -> Ledger:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()

    def __len__(self) -> int:
        return int(self._conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0])

    def _family_count(self, hypothesis: str | None) -> int:
        row = self._conn.execute(
            _SQL_FAMILY_COUNT, (hypothesis, *sorted(UNCOUNTED_KINDS))
        ).fetchone()
        return int(row[0])

    def _last_hash(self) -> str:
        row = self._conn.execute(_SQL_LAST_HASH).fetchone()
        return str(row[0]) if row else GENESIS_HASH

    def _link(self, record_type: str, record_id: str, record_hash: str) -> None:
        self._conn.execute(_SQL_LINK, (record_type, record_id, record_hash))

    def trial_count(self, hypothesis: str | None = None) -> int:
        """Number of counted runs recorded under ``hypothesis`` (``None`` is its own family)."""
        return self._family_count(hypothesis)

    def append(
        self,
        run: RunInput,
        *,
        now: datetime | None = None,
        code_version: str | None = None,
    ) -> RunRecord:
        """Record one run and return the stored record.

        The ledger assigns the run id, the trial count, the status, and the hash chain fields
        inside one immediate transaction, so concurrent writers cannot collide.
        """
        moment = (now or datetime.now(UTC)).astimezone(UTC)
        config_json = canonical_json(run.config)
        fields: dict[str, Any] = {
            "kind": run.kind,
            "created_at": moment.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "config_hash": sha256_hex(config_json.encode("ascii")),
            "config_json": config_json,
            "data_hash": run.data_hash,
            "seed": run.seed,
            "hypothesis": run.hypothesis,
            "status": "registered" if run.hypothesis else "exploratory",
            "code_version": code_version if code_version is not None else current_code_version(),
            "result_hash": config_hash(run.result),
            "metrics_json": canonical_json(run.metrics),
        }
        day = moment.strftime("%Y%m%d")
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            today = self._conn.execute(
                "SELECT COUNT(*) FROM runs WHERE run_id LIKE ?", (f"r-{day}-%",)
            ).fetchone()[0]
            prior = self._family_count(run.hypothesis)
            fields["run_id"] = f"r-{day}-{today + 1:04d}"
            fields["trials"] = prior if run.kind in UNCOUNTED_KINDS else prior + 1
            fields["prev_hash"] = self._last_hash()
            fields["record_hash"] = config_hash(_record_body(fields))
            self._conn.execute(_SQL_INSERT, tuple(fields[name] for name in _COLUMN_NAMES))
            self._link("run", fields["run_id"], fields["record_hash"])
            self._conn.execute("COMMIT")
        except BaseException:
            self._conn.execute("ROLLBACK")
            raise
        return self.get(fields["run_id"])

    def get(self, run_id: str) -> RunRecord:
        """Return one record.

        Raises:
            LedgerError: if no run has this id.
        """
        row = self._conn.execute(_SQL_GET, (run_id,)).fetchone()
        if row is None:
            raise LedgerError(f"no run with id {run_id}")
        return _to_record(row)

    def list_runs(self, limit: int | None = None) -> list[RunRecord]:
        """Return records in the order they were appended (the newest ``limit`` when given)."""
        if limit is None:
            rows = self._conn.execute(_SQL_LIST).fetchall()
        else:
            rows = list(reversed(self._conn.execute(_SQL_LIST_NEWEST, (limit,)).fetchall()))
        return [_to_record(row) for row in rows]

    def register(
        self, registration: RegistrationInput, *, now: datetime | None = None
    ) -> Registration:
        """Record a pre-registration and return the stored record.

        The ledger assigns the registration id and the time, derives ``max_trials`` from the
        grid, and creates the family record the first time a family is registered. A
        ``supersedes`` value must name an existing registration of the same family.

        Raises:
            LedgerError: if ``supersedes`` is unknown or belongs to another family, or the
                per-day registration limit is reached.
        """
        moment = (now or datetime.now(UTC)).astimezone(UTC)
        created_at = moment.strftime("%Y-%m-%dT%H:%M:%SZ")
        day = moment.strftime("%Y%m%d")
        content_json = canonical_json(registration.content())
        family = registration.family
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            if registration.supersedes is not None:
                target = self._conn.execute(
                    "SELECT family FROM registrations WHERE registration_id = ?",
                    (registration.supersedes,),
                ).fetchone()
                if target is None:
                    raise LedgerError(f"supersedes unknown registration {registration.supersedes}")
                if target[0] != family:
                    raise LedgerError(
                        f"registration {registration.supersedes} belongs to family "
                        f"{target[0]}, not {family}"
                    )
            today = self._conn.execute(
                "SELECT COUNT(*) FROM registrations WHERE registration_id LIKE ?",
                (f"reg-{day}-%",),
            ).fetchone()[0]
            if today >= MAX_REGISTRATIONS_PER_DAY:
                raise LedgerError(f"at most {MAX_REGISTRATIONS_PER_DAY} registrations per UTC day")
            known = self._conn.execute(
                "SELECT 1 FROM families WHERE family_id = ?", (family,)
            ).fetchone()
            if known is None:
                fam: dict[str, Any] = {
                    "family_id": family,
                    "created_at": created_at,
                    "prev_hash": self._last_hash(),
                }
                fam["record_hash"] = config_hash(_family_body(fam))
                self._conn.execute(_SQL_FAMILY_INSERT, tuple(fam[name] for name in _FAMILY_COLUMNS))
                self._link("family", family, fam["record_hash"])
            fields: dict[str, Any] = {
                "registration_id": f"reg-{day}-{today + 1:02d}",
                "family": family,
                "created_at": created_at,
                "supersedes": registration.supersedes,
                "content_json": content_json,
                "content_hash": sha256_hex(content_json.encode("ascii")),
                "max_trials": registration.grid.max_trials,
                "prev_hash": self._last_hash(),
            }
            fields["record_hash"] = config_hash(_registration_body(fields))
            self._conn.execute(
                _SQL_REG_INSERT, tuple(fields[name] for name in _REGISTRATION_COLUMNS)
            )
            self._link("registration", fields["registration_id"], fields["record_hash"])
            self._conn.execute("COMMIT")
        except BaseException:
            self._conn.execute("ROLLBACK")
            raise
        return self.get_registration(fields["registration_id"])

    def get_registration(self, registration_id: str) -> Registration:
        """Return one registration.

        Raises:
            LedgerError: if no registration has this id.
        """
        row = self._conn.execute(_SQL_REG_GET, (registration_id,)).fetchone()
        if row is None:
            raise LedgerError(f"no registration with id {registration_id}")
        return _to_registration(row)

    def list_registrations(self, family: str | None = None) -> list[Registration]:
        """Return registrations in the order they were recorded, optionally for one family."""
        if family is None:
            rows = self._conn.execute(_SQL_REG_LIST).fetchall()
        else:
            rows = self._conn.execute(_SQL_REG_LIST_FAMILY, (family,)).fetchall()
        return [_to_registration(row) for row in rows]

    def list_families(self) -> list[Family]:
        """Return family records in the order they were created."""
        return [Family(**dict(row)) for row in self._conn.execute(_SQL_FAMILY_LIST)]

    def family_summaries(self) -> list[FamilySummary]:
        """Return one summary per family, in creation order.

        Every family shows as ``unreported`` until report records exist (ADR 0006 section 6),
        so a registered family cannot drop out of view.
        """
        return [
            FamilySummary(
                family_id=row["family_id"],
                created_at=row["created_at"],
                registrations=row["registrations"],
                latest_registration=row["latest"] or "-",
                trials=self.trial_count(row["family_id"]),
                status="unreported",
            )
            for row in self._conn.execute(_SQL_FAMILY_SUMMARY).fetchall()
        ]

    def verify_chain(self) -> list[str]:
        """Recompute every hash and return a list of problems. An empty list means intact.

        The chain is walked in ``chain`` order across runs, families and registrations. Records
        missing from the chain, and chain entries without their record, are reported too.
        """
        problems: list[str] = []
        tables: dict[str, dict[str, dict[str, Any]]] = {
            "run": {r["run_id"]: dict(r) for r in self._conn.execute(_SQL_VERIFY)},
            "family": {r["family_id"]: dict(r) for r in self._conn.execute(_SQL_FAMILY_LIST)},
            "registration": {
                r["registration_id"]: dict(r) for r in self._conn.execute(_SQL_REG_LIST)
            },
        }
        expected_prev = GENESIS_HASH
        entries = self._conn.execute(
            "SELECT pos, record_type, record_id, record_hash FROM chain ORDER BY pos"
        ).fetchall()
        for pos, record_type, record_id, entry_hash in entries:
            data = tables.get(record_type, {}).pop(record_id, None)
            label = _label(record_type, record_id, data)
            if data is None:
                problems.append(f"{label}: record is missing (chain position {pos})")
                continue
            if data["prev_hash"] != expected_prev:
                problems.append(f"{label}: previous hash does not match the preceding record")
            if config_hash(_BODIES[record_type](data)) != data["record_hash"]:
                problems.append(f"{label}: record hash does not match the record content")
            if entry_hash != data["record_hash"]:
                problems.append(f"chain position {pos}: entry does not match the record {label}")
            if record_type == "run" and (
                sha256_hex(data["config_json"].encode("ascii")) != data["config_hash"]
            ):
                problems.append(f"{label}: config hash does not match the stored config")
            if record_type == "registration" and (
                sha256_hex(data["content_json"].encode("ascii")) != data["content_hash"]
            ):
                problems.append(f"{label}: content hash does not match the stored content")
            expected_prev = data["record_hash"]
        for record_type, remaining in tables.items():
            for record_id, data in remaining.items():
                problems.append(f"{_label(record_type, record_id, data)}: not in the hash chain")
        return problems


_BODIES = {"run": _record_body, "family": _family_body, "registration": _registration_body}


def _label(record_type: str, record_id: str, data: dict[str, Any] | None) -> str:
    if record_type == "run":
        return f"seq {data['seq']} ({record_id})" if data else f"run {record_id}"
    return f"{record_type} {record_id}"
