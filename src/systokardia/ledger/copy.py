"""Copying a ledger to a new path, for moving the default ledger into the data home.

The source is opened read-only and never changed, not even by a schema upgrade: the copy is
taken first and only the copy is opened as a ledger. The copy must verify before it is placed.
"""

from __future__ import annotations

import contextlib
import os
import sqlite3
import tempfile
from pathlib import Path

from systokardia.core.errors import LedgerError
from systokardia.core.files import place_new_file
from systokardia.ledger.store import Ledger


def _snapshot(source: Path, temp: Path) -> None:
    """Copy ``source`` into ``temp`` with SQLite's backup API, reading the source only."""
    try:
        reader = sqlite3.connect(f"{source.resolve().as_uri()}?mode=ro", uri=True)
        try:
            writer = sqlite3.connect(temp)
            try:
                reader.backup(writer)
            finally:
                writer.close()
        finally:
            reader.close()
    except sqlite3.DatabaseError as exc:
        raise LedgerError(f"{source} cannot be copied: {exc}") from exc


def copy_ledger(source: Path, target: Path) -> int:
    """Copy the ledger at ``source`` to ``target`` and return the number of chained records.

    The copy is upgraded to the current schema and its hash chain is verified before it is
    placed. ``source`` is left exactly as it was.

    Raises:
        LedgerError: if ``source`` is missing or not a ledger, ``target`` exists, or the copy
            does not verify.
    """
    if not source.is_file():
        raise LedgerError(f"no ledger at {source}")
    if target.exists():
        raise LedgerError(f"{target} already exists; a ledger is never replaced")
    target.parent.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(dir=target.parent, prefix=".ledger.", suffix=".tmp")
    os.close(handle)
    temp = Path(name)
    try:
        _snapshot(source, temp)
        with Ledger(temp) as copy:
            problems = copy.verify_chain()
            count = copy.record_count()
        if problems:
            raise LedgerError(f"the ledger at {source} does not verify: {problems[0]}")
        try:
            place_new_file(temp, target)
        except FileExistsError as exc:
            raise LedgerError(f"{target} already exists; a ledger is never replaced") from exc
    finally:
        with contextlib.suppress(FileNotFoundError):
            temp.unlink()
    return count
