"""Append-only SQLite ledger with a hash chain. See ADR 0001, ADR 0002, ADR 0006 and ADR 0007.

Runs, families, registrations and datasets live in their own tables, and every record of any
type is linked into one hash chain whose order is kept in the ``chain`` table. A registration
therefore proves its position relative to the runs around it.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType
from typing import Any

from pydantic import ValidationError

from systokardia.core.errors import GuardrailError, LedgerError
from systokardia.core.hashing import canonical_json, config_hash, sha256_hex
from systokardia.ledger.datasets import DatasetInput, DatasetRecord
from systokardia.ledger.models import COUNTED_RUN_KINDS, RECORD_VERSION, RunInput, RunRecord
from systokardia.ledger.provenance import current_code_version
from systokardia.ledger.registration import (
    Family,
    FamilySummary,
    Registration,
    RegistrationInput,
)

GENESIS_HASH = "0" * 64
SCHEMA_VERSION = 4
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

# Version 3 gives runs a family, a run kind and a trial index (ADR 0006 sections 2 and 9).
# Columns are added, never filled in for old rows: those keep ``record_version`` 1.
_SCHEMA_V3 = """
ALTER TABLE runs ADD COLUMN record_version INTEGER NOT NULL DEFAULT 1;
ALTER TABLE runs ADD COLUMN run_kind TEXT;
ALTER TABLE runs ADD COLUMN family TEXT;
ALTER TABLE runs ADD COLUMN registration_id TEXT;
ALTER TABLE runs ADD COLUMN segment TEXT;
ALTER TABLE runs ADD COLUMN manifest_hash TEXT;
ALTER TABLE runs ADD COLUMN reason TEXT;
ALTER TABLE runs ADD COLUMN statistic REAL;
ALTER TABLE runs ADD COLUMN returns_hash TEXT;
ALTER TABLE runs ADD COLUMN counted INTEGER;
ALTER TABLE runs ADD COLUMN trial_index INTEGER;
CREATE UNIQUE INDEX IF NOT EXISTS runs_trial_identity
ON runs (COALESCE(family, ''), config_hash, COALESCE(data_hash, '')) WHERE counted = 1;
CREATE INDEX IF NOT EXISTS runs_family ON runs (family);
CREATE INDEX IF NOT EXISTS runs_registration ON runs (registration_id);
"""

# Version 4 adds dataset records (ADR 0007). SQLite cannot change a CHECK constraint in place,
# so the chain table is rebuilt in the documented way: create the new table, copy every row
# verbatim (positions and hashes included), drop the old table and rename. It runs inside the
# migration transaction, so either all rows move or nothing changes. DROP TABLE does not fire
# the DELETE trigger; the triggers are created again on the new table. ``verify_chain`` still
# proves every record, because the hashes live in the records and are copied, not recomputed.
_SCHEMA_V4 = """
CREATE TABLE chain_v4 (
    pos          INTEGER PRIMARY KEY AUTOINCREMENT,
    record_type  TEXT    NOT NULL
                 CHECK (record_type IN ('run', 'family', 'registration', 'dataset')),
    record_id    TEXT    NOT NULL,
    record_hash  TEXT    NOT NULL UNIQUE,
    UNIQUE (record_type, record_id)
);
INSERT INTO chain_v4 (pos, record_type, record_id, record_hash)
SELECT pos, record_type, record_id, record_hash FROM chain ORDER BY pos;
DROP TABLE chain;
ALTER TABLE chain_v4 RENAME TO chain;
CREATE TRIGGER chain_no_update BEFORE UPDATE ON chain
BEGIN SELECT RAISE(ABORT, 'ledger is append-only'); END;
CREATE TRIGGER chain_no_delete BEFORE DELETE ON chain
BEGIN SELECT RAISE(ABORT, 'ledger is append-only'); END;
CREATE TABLE datasets (
    seq                   INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset_id            TEXT    NOT NULL UNIQUE,
    created_at            TEXT    NOT NULL,
    provider              TEXT    NOT NULL,
    symbol                TEXT    NOT NULL,
    dataset               TEXT    NOT NULL,
    period                TEXT    NOT NULL,
    content_hash          TEXT    NOT NULL,
    file_hash             TEXT    NOT NULL,
    row_count             INTEGER NOT NULL,
    normalization_version INTEGER NOT NULL,
    manifest_json         TEXT    NOT NULL,
    prev_hash             TEXT    NOT NULL,
    record_hash           TEXT    NOT NULL UNIQUE
);
CREATE INDEX datasets_key ON datasets (provider, symbol, dataset, period);
CREATE INDEX datasets_content ON datasets (content_hash);
CREATE TRIGGER datasets_no_update BEFORE UPDATE ON datasets
BEGIN SELECT RAISE(ABORT, 'ledger is append-only'); END;
CREATE TRIGGER datasets_no_delete BEFORE DELETE ON datasets
BEGIN SELECT RAISE(ABORT, 'ledger is append-only'); END;
"""

# Each step takes a ledger from the previous schema version to the next one.
_MIGRATIONS: tuple[tuple[int, str], ...] = (
    (1, "_SCHEMA_V1"),
    (2, "_SCHEMA_V2"),
    (2, "_BACKFILL_CHAIN"),
    (3, "_SCHEMA_V3"),
    (4, "_SCHEMA_V4"),
)

_COLUMN_NAMES = (
    "run_id",
    "record_version",
    "kind",
    "run_kind",
    "created_at",
    "config_hash",
    "config_json",
    "data_hash",
    "seed",
    "family",
    "registration_id",
    "segment",
    "manifest_hash",
    "reason",
    "statistic",
    "returns_hash",
    "hypothesis",
    "status",
    "counted",
    "trial_index",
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
_SQL_INSERT = f"INSERT INTO runs ({_COLUMNS}) VALUES ({_MARKS})"  # noqa: S608
_SQL_GET = f"SELECT {_COLUMNS} FROM runs WHERE run_id = ?"  # noqa: S608
_SQL_LIST = f"SELECT {_COLUMNS} FROM runs ORDER BY seq"  # noqa: S608
_SQL_LIST_NEWEST = f"SELECT {_COLUMNS} FROM runs ORDER BY seq DESC LIMIT ?"  # noqa: S608
_SQL_VERIFY = f"SELECT seq, {_COLUMNS} FROM runs ORDER BY seq"  # noqa: S608
# Record version 1 runs predate run kinds: their family was the ``hypothesis`` field and every
# run except ``selftest`` counted, without the triple de-duplication of ADR 0006.
_SQL_FAMILY_COUNT = """
SELECT COUNT(*) FROM runs WHERE
  (record_version >= 2 AND counted = 1 AND family IS :family
   AND (:run_kind IS NULL OR run_kind = :run_kind))
  OR (record_version = 1 AND hypothesis IS :family AND kind <> 'selftest'
      AND (:run_kind IS NULL OR :run_kind = 'exploration'))
"""
_SQL_TRIAL_LOOKUP = """
SELECT trial_index FROM runs
WHERE record_version >= 2 AND counted = 1 AND family IS ? AND config_hash = ? AND data_hash IS ?
"""
_EVALUATION_READ = "segment = 'evaluation' AND run_kind IN ('confirmatory', 'abandoned')"
_SQL_PASS_TAKEN = (
    "SELECT 1 FROM runs WHERE registration_id = ? AND config_hash = ? "  # noqa: S608
    f"AND {_EVALUATION_READ} LIMIT 1"
)
_SQL_EVALUATION_PASSES = (
    "SELECT COUNT(DISTINCT registration_id) FROM runs WHERE family = ? "  # noqa: S608
    f"AND {_EVALUATION_READ}"
)
#: A family is reported once a valid report covers one of its runs on the evaluation segment.
_SQL_REPORTED = """
SELECT EXISTS (
  SELECT 1 FROM runs WHERE family = ? AND run_kind = 'report'
    AND json_extract(metrics_json, '$.validity') = 'valid'
    AND json_extract(metrics_json, '$.evaluated_run_kind') = 'confirmatory'
)
"""
_SQL_POST_HOC = """
SELECT EXISTS (
  SELECT 1 FROM runs r JOIN chain c ON c.record_type = 'run' AND c.record_id = r.run_id
  WHERE r.family = ? AND r.segment = 'evaluation' AND r.run_kind IN ('confirmatory', 'abandoned')
    AND c.pos < (SELECT pos FROM chain WHERE record_type = 'registration' AND record_id = ?)
)
"""
_SQL_HEAD = "SELECT registration_id FROM registrations WHERE family = ? ORDER BY seq DESC LIMIT 1"
_SQL_LAST_HASH = "SELECT record_hash FROM chain ORDER BY pos DESC LIMIT 1"
_SQL_LINK = "INSERT INTO chain (record_type, record_id, record_hash) VALUES (?, ?, ?)"

_DATASET_COLUMNS = (
    "dataset_id",
    "created_at",
    "provider",
    "symbol",
    "dataset",
    "period",
    "content_hash",
    "file_hash",
    "row_count",
    "normalization_version",
    "manifest_json",
    "prev_hash",
    "record_hash",
)
_DS = ", ".join(_DATASET_COLUMNS)
_SQL_DATASET_INSERT = (
    f"INSERT INTO datasets ({_DS}) "  # noqa: S608
    f"VALUES ({','.join('?' for _ in _DATASET_COLUMNS)})"
)
_SQL_DATASET_GET = f"SELECT {_DS} FROM datasets WHERE dataset_id = ?"  # noqa: S608
_SQL_DATASET_LIST = f"SELECT {_DS} FROM datasets ORDER BY seq"  # noqa: S608
#: Every stated field of a dataset record; a record equal on all of them is not added again.
_SQL_DATASET_SAME = (
    "SELECT dataset_id FROM datasets WHERE provider = ? AND symbol = ? AND dataset = ? "
    "AND period = ? AND content_hash = ? AND file_hash = ? AND row_count = ? "
    "AND normalization_version = ? AND manifest_json = ? ORDER BY seq DESC LIMIT 1"
)
_DATASET_SAME_FIELDS = (
    "provider",
    "symbol",
    "dataset",
    "period",
    "content_hash",
    "file_hash",
    "row_count",
    "normalization_version",
    "manifest_json",
)
#: Fields of a dataset record kept together as canonical JSON.
_MANIFEST_FIELDS = ("source_hashes", "table_schema", "report")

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


@dataclass(frozen=True)
class ChainEntry:
    """One record of the hash chain with exactly the fields its ``record_hash`` covers.

    ``canonical_json(body)`` is the text that was hashed, so its SHA-256 is ``record_hash``.
    """

    pos: int
    record_type: str
    record_id: str
    record_hash: str
    body: dict[str, Any]


def _record_body(row: dict[str, Any]) -> dict[str, Any]:
    """Return the fields of a run covered by ``record_hash``, by record version."""
    if row.get("record_version") in (None, 1):
        return _record_body_v1(row)
    body = _record_body_v1(row)
    del body["hypothesis"]
    body.update(
        record_version=row["record_version"],
        run_kind=row["run_kind"],
        family=row["family"],
        registration_id=row["registration_id"],
        segment=row["segment"],
        manifest_hash=row["manifest_hash"],
        reason=row["reason"],
        statistic=row["statistic"],
        returns_hash=row["returns_hash"],
        counted=bool(row["counted"]),
        trial_index=row["trial_index"],
    )
    return body


def _record_body_v1(row: dict[str, Any]) -> dict[str, Any]:
    """Record version 1 layout, kept unchanged so old records still verify."""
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


def _dataset_body(row: dict[str, Any]) -> dict[str, Any]:
    """Return the fields of a dataset record covered by ``record_hash``."""
    body = {name: row[name] for name in _DATASET_COLUMNS if name != "record_hash"}
    body["manifest"] = json.loads(body.pop("manifest_json"))
    body["record_type"] = "dataset"
    return body


def _to_dataset(row: sqlite3.Row) -> DatasetRecord:
    data = dict(row)
    try:
        data.update(json.loads(data.pop("manifest_json")))
        return DatasetRecord.model_validate(data)
    except (ValueError, ValidationError) as exc:
        raise LedgerError(
            f"dataset {data['dataset_id']} has an unreadable manifest: {exc}"
        ) from exc


def _to_registration(row: sqlite3.Row, post_hoc: bool) -> Registration:
    data = dict(row)
    data["post_hoc"] = post_hoc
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
    if data["record_version"] == 1:
        # Report version 1 runs by the rule they were written under; nothing is rewritten.
        counted = data["kind"] != "selftest"
        data["family"] = data["hypothesis"]
        data["run_kind"] = "exploration" if counted else "selftest"
        data["trial_index"] = data["trials"] if counted else None
        data["counted"] = counted
    else:
        data["counted"] = bool(data["counted"])
    return RunRecord(**data)


def _statements(script: str) -> list[str]:
    """Split a SQL script into complete statements, keeping trigger bodies whole."""
    statements: list[str] = []
    buffer = ""
    for line in script.splitlines(keepends=True):
        buffer += line
        if sqlite3.complete_statement(buffer):
            statements.append(buffer)
            buffer = ""
    if buffer.strip():
        statements.append(buffer)
    return statements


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
            if version not in range(SCHEMA_VERSION + 1):
                raise LedgerError(f"unsupported ledger schema version {version}")
            if version != SCHEMA_VERSION:
                self._migrate()
        except Exception as exc:
            conn.close()
            if isinstance(exc, sqlite3.DatabaseError):
                raise LedgerError(f"{path} is not a usable ledger: {exc}") from exc
            raise

    def _migrate(self) -> None:
        """Create or upgrade the schema in one transaction: all steps or none."""
        conn = self._conn
        conn.execute("BEGIN IMMEDIATE")
        try:
            # Read again under the lock: another process may have migrated in the meantime.
            version = conn.execute("PRAGMA user_version").fetchone()[0]
            for target, name in _MIGRATIONS:
                if version < target:
                    # Looked up by name at call time, so a test can swap a script.
                    for statement in _statements(globals()[name]):
                        conn.execute(statement)
            conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
            conn.execute("COMMIT")
        except BaseException:
            conn.execute("ROLLBACK")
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

    def record_count(self) -> int:
        """Number of records of every type in the hash chain."""
        return int(self._conn.execute("SELECT COUNT(*) FROM chain").fetchone()[0])

    def __len__(self) -> int:
        return int(self._conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0])

    def _family_count(self, family: str | None, run_kind: str | None = None) -> int:
        row = self._conn.execute(
            _SQL_FAMILY_COUNT, {"family": family, "run_kind": run_kind}
        ).fetchone()
        return int(row[0])

    def _registration(self, row: sqlite3.Row) -> Registration:
        post_hoc = self._conn.execute(
            _SQL_POST_HOC, (row["family"], row["registration_id"])
        ).fetchone()[0]
        return _to_registration(row, bool(post_hoc))

    def _check_registration(self, run: RunInput, family: str | None, created_at: str) -> str:
        """Apply the evaluation guardrail and return the run's family (ADR 0006 section 4)."""
        reg_id = run.registration_id
        row = self._conn.execute(_SQL_REG_GET, (reg_id,)).fetchone()
        if row is None:
            raise GuardrailError(f"unknown registration {reg_id}")
        registration = _to_registration(row, post_hoc=False)
        if family is not None and family != registration.family:
            raise GuardrailError(
                f"registration {reg_id} belongs to family {registration.family}, not {family}"
            )
        if registration.created_at > created_at:
            raise GuardrailError(f"registration {reg_id} was registered after this run")
        if run.run_kind != "verify":
            head = self._conn.execute(_SQL_HEAD, (registration.family,)).fetchone()[0]
            if head != reg_id:
                raise GuardrailError(
                    f"registration {reg_id} is superseded; the latest one is {head}"
                )
        if run.segment == "evaluation":
            if run.manifest_hash != registration.data_scope.manifest_hash:
                raise GuardrailError(
                    f"manifest hash does not match the data scope of registration {reg_id}"
                )
            problem = registration.grid.problem_with(run.config)
            if problem is not None:
                raise GuardrailError(f"{problem} (registration {reg_id})")
        return registration.family

    def _last_hash(self) -> str:
        row = self._conn.execute(_SQL_LAST_HASH).fetchone()
        return str(row[0]) if row else GENESIS_HASH

    def _link(self, record_type: str, record_id: str, record_hash: str) -> None:
        self._conn.execute(_SQL_LINK, (record_type, record_id, record_hash))

    def trial_count(self, family: str | None = None, *, run_kind: str | None = None) -> int:
        """Number of trials in ``family`` (``None`` is its own family).

        A trial is a distinct (family, config hash, data hash) triple of a counted run kind
        (ADR 0006 section 2). With ``run_kind``, only trials first recorded by that kind.
        """
        return self._family_count(family, run_kind)

    def append(
        self,
        run: RunInput,
        *,
        now: datetime | None = None,
        code_version: str | None = None,
    ) -> RunRecord:
        """Record one run and return the stored record.

        The ledger assigns the run id, the trial index and count, the status, and the hash chain
        fields inside one immediate transaction, so concurrent writers cannot collide. A run that
        names a registration passes the evaluation guardrail first.

        Raises:
            GuardrailError: if the registration checks of ADR 0006 section 4 fail.
        """
        moment = (now or datetime.now(UTC)).astimezone(UTC)
        created_at = moment.strftime("%Y-%m-%dT%H:%M:%SZ")
        config_json = canonical_json(run.config)
        fields: dict[str, Any] = {
            "record_version": RECORD_VERSION,
            "kind": run.kind,
            "run_kind": run.run_kind,
            "created_at": created_at,
            "config_hash": sha256_hex(config_json.encode("ascii")),
            "config_json": config_json,
            "data_hash": run.data_hash,
            "seed": run.seed,
            "registration_id": run.registration_id,
            "segment": run.segment,
            "manifest_hash": run.manifest_hash,
            "reason": run.reason,
            "statistic": run.statistic,
            "returns_hash": run.returns_hash,
            "hypothesis": None,
            "status": "registered" if run.registration_id else "exploratory",
            "code_version": code_version if code_version is not None else current_code_version(),
            "result_hash": config_hash(run.result),
            "metrics_json": canonical_json(run.metrics),
        }
        day = moment.strftime("%Y%m%d")
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            family = run.family
            if run.registration_id is not None:
                family = self._check_registration(run, family, created_at)
                if (
                    run.run_kind in ("confirmatory", "abandoned")
                    and self._conn.execute(
                        _SQL_PASS_TAKEN, (run.registration_id, fields["config_hash"])
                    ).fetchone()
                ):
                    raise GuardrailError(
                        f"registration {run.registration_id} already evaluated this "
                        "configuration; a second pass needs a superseding registration"
                    )
            fields["family"] = family
            today = self._conn.execute(
                "SELECT COUNT(*) FROM runs WHERE run_id LIKE ?", (f"r-{day}-%",)
            ).fetchone()[0]
            prior = self._family_count(family)
            existing = None
            if run.run_kind in COUNTED_RUN_KINDS:
                existing = self._conn.execute(
                    _SQL_TRIAL_LOOKUP, (family, fields["config_hash"], run.data_hash)
                ).fetchone()
            fields["counted"] = run.run_kind in COUNTED_RUN_KINDS and existing is None
            if fields["counted"]:
                fields["trial_index"] = fields["trials"] = prior + 1
            else:
                fields["trial_index"] = existing[0] if existing else None
                fields["trials"] = prior
            fields["run_id"] = f"r-{day}-{today + 1:04d}"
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
        grid, and creates the family record the first time a family is registered. The
        supersedes chain of a family is linear: the first registration supersedes nothing and
        every later one supersedes the latest.

        Raises:
            LedgerError: if ``supersedes`` is unknown, belongs to another family or is not the
                latest registration of the family, or the per-day limit is reached.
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
            head = self._conn.execute(_SQL_HEAD, (family,)).fetchone()
            if head is not None and registration.supersedes != head[0]:
                raise LedgerError(
                    f"family {family} already has registrations; a new registration "
                    f"must supersede {head[0]}, the latest one"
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

    def record_dataset(
        self, dataset: DatasetInput, *, now: datetime | None = None
    ) -> DatasetRecord:
        """Record a cached dataset and return the stored record (ADR 0007 section 3).

        The ledger assigns the dataset id (``ds-YYYYMMDD-NNNN``), the time and the chain fields.
        A record equal to an earlier one in every stated field is not added again; the earlier
        record is returned. A record that differs in any field, for example a new content hash
        for the same provider, symbol, dataset and period, is added.
        """
        moment = (now or datetime.now(UTC)).astimezone(UTC)
        day = moment.strftime("%Y%m%d")
        values = dataset.model_dump(mode="json")
        fields: dict[str, Any] = {name: values[name] for name in _DATASET_COLUMNS if name in values}
        fields["created_at"] = moment.strftime("%Y-%m-%dT%H:%M:%SZ")
        manifest = {name: values[name] for name in _MANIFEST_FIELDS}
        if values["provenance"]:
            # Only when present, so records without provenance keep their earlier bytes.
            manifest["provenance"] = values["provenance"]
        if values["synthetic"]:
            # Only when true, so records of real data keep their earlier bytes.
            manifest["synthetic"] = True
        fields["manifest_json"] = canonical_json(manifest)
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            same = self._conn.execute(
                _SQL_DATASET_SAME, tuple(fields[name] for name in _DATASET_SAME_FIELDS)
            ).fetchone()
            if same is not None:
                self._conn.execute("COMMIT")
                return self.get_dataset(same[0])
            today = self._conn.execute(
                "SELECT COUNT(*) FROM datasets WHERE dataset_id LIKE ?", (f"ds-{day}-%",)
            ).fetchone()[0]
            fields["dataset_id"] = f"ds-{day}-{today + 1:04d}"
            fields["prev_hash"] = self._last_hash()
            fields["record_hash"] = config_hash(_dataset_body(fields))
            self._conn.execute(
                _SQL_DATASET_INSERT, tuple(fields[name] for name in _DATASET_COLUMNS)
            )
            self._link("dataset", fields["dataset_id"], fields["record_hash"])
            self._conn.execute("COMMIT")
        except BaseException:
            self._conn.execute("ROLLBACK")
            raise
        return self.get_dataset(fields["dataset_id"])

    def get_dataset(self, dataset_id: str) -> DatasetRecord:
        """Return one dataset record.

        Raises:
            LedgerError: if no dataset has this id.
        """
        row = self._conn.execute(_SQL_DATASET_GET, (dataset_id,)).fetchone()
        if row is None:
            raise LedgerError(f"no dataset with id {dataset_id}")
        return _to_dataset(row)

    def list_datasets(self) -> list[DatasetRecord]:
        """Return dataset records in the order they were recorded."""
        return [_to_dataset(row) for row in self._conn.execute(_SQL_DATASET_LIST)]

    def get_registration(self, registration_id: str) -> Registration:
        """Return one registration.

        Raises:
            LedgerError: if no registration has this id.
        """
        row = self._conn.execute(_SQL_REG_GET, (registration_id,)).fetchone()
        if row is None:
            raise LedgerError(f"no registration with id {registration_id}")
        return self._registration(row)

    def list_registrations(self, family: str | None = None) -> list[Registration]:
        """Return registrations in the order they were recorded, optionally for one family."""
        if family is None:
            rows = self._conn.execute(_SQL_REG_LIST).fetchall()
        else:
            rows = self._conn.execute(_SQL_REG_LIST_FAMILY, (family,)).fetchall()
        return [self._registration(row) for row in rows]

    def list_families(self) -> list[Family]:
        """Return family records in the order they were created."""
        return [Family(**dict(row)) for row in self._conn.execute(_SQL_FAMILY_LIST)]

    def family_summaries(self) -> list[FamilySummary]:
        """Return one summary per family, in creation order.

        A family shows as ``unreported`` until a valid validation report of one of its
        confirmatory runs is recorded, whatever that report found (ADR 0006 section 6), so a
        registered family cannot drop out of view.
        """
        return [
            FamilySummary(
                family_id=row["family_id"],
                created_at=row["created_at"],
                registrations=row["registrations"],
                latest_registration=row["latest"] or "-",
                trials=self.trial_count(row["family_id"]),
                confirmatory_trials=self.trial_count(row["family_id"], run_kind="confirmatory"),
                evaluation_passes=self._conn.execute(
                    _SQL_EVALUATION_PASSES, (row["family_id"],)
                ).fetchone()[0],
                status=(
                    "reported"
                    if self._conn.execute(_SQL_REPORTED, (row["family_id"],)).fetchone()[0]
                    else "unreported"
                ),
            )
            for row in self._conn.execute(_SQL_FAMILY_SUMMARY).fetchall()
        ]

    def chain_entries(self) -> list[ChainEntry]:
        """Return every chained record in chain order, with the body its hash covers.

        Raises:
            LedgerError: if the chain is broken (see ``verify_chain``).
        """
        problems = self.verify_chain()
        if problems:
            raise LedgerError(f"the hash chain is broken: {problems[0]}")
        queries = {
            "run": (_SQL_VERIFY, "run_id"),
            "family": (_SQL_FAMILY_LIST, "family_id"),
            "registration": (_SQL_REG_LIST, "registration_id"),
            "dataset": (_SQL_DATASET_LIST, "dataset_id"),
        }
        rows = {
            kind: {r[key]: dict(r) for r in self._conn.execute(sql)}
            for kind, (sql, key) in queries.items()
        }
        entries = self._conn.execute(
            "SELECT pos, record_type, record_id, record_hash FROM chain ORDER BY pos"
        ).fetchall()
        return [
            ChainEntry(
                pos=pos,
                record_type=record_type,
                record_id=record_id,
                record_hash=record_hash,
                body=_BODIES[record_type](rows[record_type][record_id]),
            )
            for pos, record_type, record_id, record_hash in entries
        ]

    def verify_chain(self) -> list[str]:
        """Recompute every hash and return a list of problems. An empty list means intact.

        The chain is walked in ``chain`` order across every record type. Records
        missing from the chain, and chain entries without their record, are reported too.
        """
        problems: list[str] = []
        tables: dict[str, dict[str, dict[str, Any]]] = {
            "run": {r["run_id"]: dict(r) for r in self._conn.execute(_SQL_VERIFY)},
            "family": {r["family_id"]: dict(r) for r in self._conn.execute(_SQL_FAMILY_LIST)},
            "registration": {
                r["registration_id"]: dict(r) for r in self._conn.execute(_SQL_REG_LIST)
            },
            "dataset": {r["dataset_id"]: dict(r) for r in self._conn.execute(_SQL_DATASET_LIST)},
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


_BODIES = {
    "run": _record_body,
    "family": _family_body,
    "registration": _registration_body,
    "dataset": _dataset_body,
}


def _label(record_type: str, record_id: str, data: dict[str, Any] | None) -> str:
    if record_type == "run":
        return f"seq {data['seq']} ({record_id})" if data else f"run {record_id}"
    return f"{record_type} {record_id}"
