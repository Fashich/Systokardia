"""Append-only SQLite ledger with a hash chain. See ADR 0001 and ADR 0002."""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType
from typing import Any

from systokardia.core.errors import LedgerError
from systokardia.core.hashing import canonical_json, config_hash, sha256_hex
from systokardia.ledger.models import UNCOUNTED_KINDS, RunInput, RunRecord
from systokardia.ledger.provenance import current_code_version

GENESIS_HASH = "0" * 64
SCHEMA_VERSION = 1
_MEMORY = ":memory:"

_SCHEMA = """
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
            if version not in (0, SCHEMA_VERSION):
                raise LedgerError(f"unsupported ledger schema version {version}")
            conn.executescript(_SCHEMA)
            conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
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
            last = self._conn.execute(
                "SELECT record_hash FROM runs ORDER BY seq DESC LIMIT 1"
            ).fetchone()
            fields["run_id"] = f"r-{day}-{today + 1:04d}"
            fields["trials"] = prior if run.kind in UNCOUNTED_KINDS else prior + 1
            fields["prev_hash"] = last[0] if last else GENESIS_HASH
            fields["record_hash"] = config_hash(_record_body(fields))
            self._conn.execute(_SQL_INSERT, tuple(fields[name] for name in _COLUMN_NAMES))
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

    def verify_chain(self) -> list[str]:
        """Recompute every hash and return a list of problems. An empty list means intact."""
        problems: list[str] = []
        expected_prev = GENESIS_HASH
        rows = self._conn.execute(_SQL_VERIFY).fetchall()
        for row in rows:
            data = dict(row)
            label = f"seq {data['seq']} ({data['run_id']})"
            if data["prev_hash"] != expected_prev:
                problems.append(f"{label}: previous hash does not match the preceding record")
            if config_hash(_record_body(data)) != data["record_hash"]:
                problems.append(f"{label}: record hash does not match the record content")
            if sha256_hex(data["config_json"].encode("ascii")) != data["config_hash"]:
                problems.append(f"{label}: config hash does not match the stored config")
            expected_prev = data["record_hash"]
        return problems
