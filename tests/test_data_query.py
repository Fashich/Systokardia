"""Tests for read-only DuckDB queries over Parquet files (ADR 0007 sections 1 and 6)."""

from __future__ import annotations

from pathlib import Path

import duckdb
import polars as pl
import pytest

from conftest import TEST_SCHEMA, sample_table
from systokardia.core import DataError
from systokardia.data import query as query_module
from systokardia.data import query_parquet, write_parquet

#: Test file content that a query must neither overwrite nor read.
ESCAPE_TEXT = "a,b\n1,2\n"


@pytest.fixture
def files(tmp_path: Path) -> list[Path]:
    first = write_parquet(sample_table(), tmp_path / "data" / "2025-01.parquet", TEST_SCHEMA)
    later = sample_table().with_columns(pl.col("trade_id") + 3, pl.col("time_us") + 3_000_000)
    second = write_parquet(later, tmp_path / "data" / "2025-02.parquet", TEST_SCHEMA)
    return [first.path, second.path]


def test_query_reads_every_file(files: list[Path]) -> None:
    result = query_parquet(
        "SELECT count(*) AS n, max(trade_id) AS last FROM trades", {"trades": files}
    )
    assert result.to_dicts() == [{"n": 6, "last": 6}]


def test_query_parameters(files: list[Path]) -> None:
    result = query_parquet(
        "SELECT trade_id FROM trades WHERE price > ? ORDER BY trade_id",
        {"trades": files},
        params=[10.6],
    )
    assert result["trade_id"].to_list() == [2, 3, 5, 6]


def test_two_tables(files: list[Path]) -> None:
    result = query_parquet(
        "SELECT count(*) AS n FROM a JOIN b USING (trade_id)",
        {"a": files[:1], "b": files},
    )
    assert result.to_dicts() == [{"n": 3}]


@pytest.mark.parametrize(
    "template",
    [
        "COPY trades TO '{out}'",
        "SELECT * FROM read_parquet('{src}')",
        "ATTACH '{out}.db' AS other",
        "SET enable_external_access = true",
        "INSTALL httpfs",
    ],
)
def test_nothing_outside_the_registered_tables_is_reachable(
    files: list[Path], tmp_path: Path, template: str
) -> None:
    out = (tmp_path / "escape.csv").as_posix()
    sql = template.format(out=out, src=files[0].as_posix())
    with pytest.raises(DataError, match=r"query failed|single SELECT"):
        query_parquet(sql, {"trades": files})
    assert not (tmp_path / "escape.csv").exists()
    assert not (tmp_path / "escape.csv.db").exists()


@pytest.mark.parametrize(
    "sql", ["CREATE TABLE t AS SELECT 1", "SELECT 1; SELECT 2", "PRAGMA version", ""]
)
def test_only_one_select_is_accepted(files: list[Path], sql: str) -> None:
    with pytest.raises(DataError, match="single SELECT"):
        query_parquet(sql, {"trades": files})


@pytest.mark.parametrize(
    "template",
    [
        "COPY trades TO '{out}'",
        "SELECT * FROM read_csv('{out}')",
        "ATTACH '{out}.db' AS other",
        "SET enable_external_access = true",
    ],
)
def test_the_sandbox_holds_even_without_the_select_check(
    files: list[Path], tmp_path: Path, template: str
) -> None:
    (tmp_path / "escape.csv").write_text(ESCAPE_TEXT, encoding="utf-8")
    connection = query_module._connect({"trades": files})
    try:
        with pytest.raises(duckdb.Error):
            connection.execute(template.format(out=(tmp_path / "escape.csv").as_posix()))
    finally:
        connection.close()
    assert (tmp_path / "escape.csv").read_text(encoding="utf-8") == ESCAPE_TEXT
    assert not (tmp_path / "escape.csv.db").exists()


def test_no_database_file_is_left_behind(files: list[Path]) -> None:
    before = sorted(files[0].parent.iterdir())
    query_parquet("SELECT 1 AS one", {"trades": files})
    assert sorted(files[0].parent.iterdir()) == before


def test_syntax_errors_become_data_errors(files: list[Path]) -> None:
    with pytest.raises(DataError, match="query failed"):
        query_parquet("SELEC 1", {"trades": files})


@pytest.mark.parametrize("name", ["", "1x", "a-b", "Trades", "a b"])
def test_table_names_are_checked(files: list[Path], name: str) -> None:
    with pytest.raises(DataError, match="table name"):
        query_parquet("SELECT 1", {name: files})


def test_missing_files_are_refused(tmp_path: Path) -> None:
    with pytest.raises(DataError, match="no Parquet file"):
        query_parquet("SELECT 1", {"trades": [tmp_path / "missing.parquet"]})


def test_a_table_needs_files() -> None:
    with pytest.raises(DataError, match="has no files"):
        query_parquet("SELECT 1", {"trades": []})
