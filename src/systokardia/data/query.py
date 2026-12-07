"""Read-only SQL over cached Parquet files through DuckDB (ADR 0007 sections 1 and 6).

Each query runs in a fresh in-memory DuckDB database; nothing is written to disk. The Parquet
files are handed to DuckDB as Arrow datasets, and then file system access is switched off and
the configuration locked. A query can read the registered tables and nothing else: no other
files, no ``COPY ... TO``, no ``ATTACH``, no extensions.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from pathlib import Path

import duckdb
import polars as pl
import pyarrow.dataset as ds

from systokardia.core.errors import DataError

_TABLE_NAME = re.compile(r"^[a-z_][a-z0-9_]{0,63}$")


def _connect(tables: Mapping[str, Sequence[Path]]) -> duckdb.DuckDBPyConnection:
    for name, files in tables.items():
        if not _TABLE_NAME.fullmatch(name):
            raise DataError(f"table name {name!r} must be lowercase letters, digits and '_'")
        if not files:
            raise DataError(f"table {name} has no files")
        for path in files:
            if not Path(path).is_file():
                raise DataError(f"no Parquet file at {path}")
    connection = duckdb.connect(":memory:")
    try:
        for name, files in tables.items():
            connection.register(name, ds.dataset([str(p) for p in files], format="parquet"))
        connection.execute("SET enable_external_access = false")
        connection.execute("SET lock_configuration = true")
    except BaseException:
        connection.close()
        raise
    return connection


def query_parquet(
    sql: str,
    tables: Mapping[str, Sequence[Path]],
    params: Sequence[object] | None = None,
) -> pl.DataFrame:
    """Run one read-only query over Parquet files and return the result.

    ``tables`` maps a table name to its files. ``params`` fill ``?`` placeholders. Exactly one
    ``SELECT`` statement is accepted; the sandbox described above is a second line of defence.

    Raises:
        DataError: for a bad table name, a missing file, anything but a single SELECT, or any
            error DuckDB reports.
    """
    connection = _connect(tables)
    try:
        statements = connection.extract_statements(sql)
        if len(statements) != 1 or statements[0].type != duckdb.StatementType.SELECT:
            raise DataError("only a single SELECT query is allowed")
        relation = connection.sql(sql, params=list(params) if params is not None else None)
        return pl.DataFrame(pl.from_arrow(relation.to_arrow_table()))
    except duckdb.Error as exc:
        raise DataError(f"query failed: {exc}") from exc
    finally:
        connection.close()
