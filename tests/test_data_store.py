"""Tests for atomic Parquet writes, source hashes and storing a dataset (ADR 0007)."""

from __future__ import annotations

import hashlib
import os
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from conftest import TEST_SCHEMA, sample_table
from systokardia.core import DataError, file_hash
from systokardia.data import (
    NORMALIZATION_VERSION,
    DataHome,
    content_hash,
    parse_checksum,
    store_dataset,
    verify_source,
    write_parquet,
)
from systokardia.data import store as data_store
from systokardia.ledger import Ledger

MOMENT = datetime(2026, 12, 7, 9, 30, tzinfo=UTC)


@pytest.fixture
def home(tmp_path: Path) -> DataHome:
    return DataHome.resolve(tmp_path / "home")


@pytest.fixture
def ledger(home: DataHome) -> Iterator[Ledger]:
    with Ledger(home.ledger_path) as handle:
        yield handle


def _leftovers(directory: Path) -> list[str]:
    return sorted(p.name for p in directory.iterdir() if p.name.endswith(".tmp"))


def test_write_parquet_places_a_read_only_file(tmp_path: Path) -> None:
    target = tmp_path / "a" / "2025-01.parquet"
    written = write_parquet(sample_table(), target, TEST_SCHEMA)
    assert target.is_file()
    assert written.path == target
    assert written.file_hash == file_hash(target)
    assert written.content_hash == content_hash(sample_table(), TEST_SCHEMA)
    assert written.rows == 3
    assert not os.access(target, os.W_OK)
    assert _leftovers(target.parent) == []
    assert pl.read_parquet(target).equals(sample_table(), null_equal=True)


def test_existing_files_are_never_replaced(tmp_path: Path) -> None:
    target = tmp_path / "2025-01.parquet"
    first = write_parquet(sample_table(), target, TEST_SCHEMA)
    with pytest.raises(DataError, match="already exists"):
        write_parquet(sample_table().head(1), target, TEST_SCHEMA)
    assert file_hash(target) == first.file_hash
    assert _leftovers(tmp_path) == []


def test_a_failed_write_leaves_nothing_behind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*_args: Any, **_kwargs: Any) -> None:
        raise OSError("disk full (test)")

    monkeypatch.setattr("pyarrow.parquet.write_table", broken)
    target = tmp_path / "2025-01.parquet"
    with pytest.raises(DataError, match="disk full"):
        write_parquet(sample_table(), target, TEST_SCHEMA)
    assert list(tmp_path.iterdir()) == []


def test_a_read_back_mismatch_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(data_store, "_read_back", lambda _path: sample_table().head(2))
    target = tmp_path / "2025-01.parquet"
    with pytest.raises(DataError, match="does not read back"):
        write_parquet(sample_table(), target, TEST_SCHEMA)
    assert list(tmp_path.iterdir()) == []


def test_without_hard_links_the_file_is_still_placed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_links(_src: Any, _dst: Any) -> None:
        raise OSError("hard links not supported (test)")

    monkeypatch.setattr("os.link", no_links)
    target = tmp_path / "2025-01.parquet"
    written = write_parquet(sample_table(), target, TEST_SCHEMA)
    assert written.file_hash == file_hash(target)
    assert _leftovers(tmp_path) == []
    with pytest.raises(DataError, match="already exists"):
        write_parquet(sample_table(), target, TEST_SCHEMA)


def test_unknown_compression_is_refused(tmp_path: Path) -> None:
    with pytest.raises(DataError, match="compression"):
        write_parquet(sample_table(), tmp_path / "x.parquet", TEST_SCHEMA, compression="rar")


def test_unnormalized_frames_are_refused_before_writing(tmp_path: Path) -> None:
    with pytest.raises(DataError, match="columns must be"):
        write_parquet(sample_table().drop("tag"), tmp_path / "x.parquet", TEST_SCHEMA)
    assert list(tmp_path.iterdir()) == []


def test_verify_source(tmp_path: Path) -> None:
    source = tmp_path / "test-source.zip"
    source.write_bytes(b"test bytes")
    digest = hashlib.sha256(b"test bytes").hexdigest()
    assert verify_source(source, digest) == digest
    assert verify_source(source, digest.upper()) == digest
    with pytest.raises(DataError, match="does not match its checksum"):
        verify_source(source, "0" * 64)
    with pytest.raises(DataError, match="not a SHA-256"):
        verify_source(source, "abc")


def test_parse_checksum() -> None:
    digest = "ab" * 32
    assert parse_checksum(f"{digest}  test-source.zip\n", "test-source.zip") == digest
    assert parse_checksum(f"{digest.upper()} *test-source.zip", "test-source.zip") == digest
    text = f"{'cd' * 32}  other.zip\n{digest}  test-source.zip\n"
    assert parse_checksum(text, "test-source.zip") == digest


@pytest.mark.parametrize(
    ("text", "message"),
    [
        (f"{'ab' * 32}  other.zip", "no checksum for test-source.zip"),
        ("nonsense", "no checksum for test-source.zip"),
        (f"{'ab' * 32}  test-source.zip\n{'cd' * 32}  test-source.zip", "more than one"),
    ],
)
def test_bad_checksum_files_are_refused(text: str, message: str) -> None:
    with pytest.raises(DataError, match=message):
        parse_checksum(text, "test-source.zip")


def test_store_dataset_writes_and_records(home: DataHome, ledger: Ledger) -> None:
    sources = {"test-source.zip": "ef" * 32}
    record = store_dataset(
        home,
        ledger,
        sample_table(),
        schema=TEST_SCHEMA,
        provider="testprov",
        symbol="TESTSYM",
        dataset="trades",
        period="2025-01",
        source_hashes=sources,
        now=MOMENT,
    )
    path = home.parquet_path("testprov", "TESTSYM", "trades", "2025-01")
    assert record.dataset_id == "ds-20261207-0001"
    assert (record.provider, record.symbol, record.dataset, record.period) == (
        "testprov",
        "TESTSYM",
        "trades",
        "2025-01",
    )
    assert record.source_hashes == sources
    assert record.file_hash == file_hash(path)
    assert record.content_hash == content_hash(sample_table(), TEST_SCHEMA)
    assert record.row_count == 3
    assert record.normalization_version == NORMALIZATION_VERSION
    assert record.table_schema == TEST_SCHEMA.describe()
    assert record.report["rows"] == 3
    assert record.report["null_counts"] == {"buyer_maker": 1, "tag": 1}
    assert ledger.list_datasets() == [record]
    assert ledger.verify_chain() == []


def test_store_dataset_normalizes_first(home: DataHome, ledger: Ledger) -> None:
    shuffled = sample_table().select(list(reversed(sample_table().columns)))
    record = store_dataset(
        home,
        ledger,
        shuffled,
        schema=TEST_SCHEMA,
        provider="testprov",
        symbol="TESTSYM",
        dataset="trades",
        period="2025-01",
    )
    stored = pl.read_parquet(home.parquet_path("testprov", "TESTSYM", "trades", "2025-01"))
    assert stored.columns == [c.name for c in TEST_SCHEMA.columns]
    assert record.source_hashes == {}


def test_compression_changes_the_file_but_not_the_content(home: DataHome, ledger: Ledger) -> None:
    records = [
        store_dataset(
            home,
            ledger,
            sample_table(),
            schema=TEST_SCHEMA,
            provider="testprov",
            symbol="TESTSYM",
            dataset="trades",
            period=period,
            compression=compression,
        )
        for period, compression in (("2025-01", "zstd"), ("2025-02", "none"))
    ]
    assert records[0].content_hash == records[1].content_hash
    assert records[0].file_hash != records[1].file_hash


def test_a_second_store_of_the_same_period_is_refused(home: DataHome, ledger: Ledger) -> None:
    def store() -> None:
        store_dataset(
            home,
            ledger,
            sample_table(),
            schema=TEST_SCHEMA,
            provider="testprov",
            symbol="TESTSYM",
            dataset="trades",
            period="2025-01",
        )

    store()
    with pytest.raises(DataError, match="already exists"):
        store()
    assert len(ledger.list_datasets()) == 1


def test_bad_names_are_refused_before_writing(home: DataHome, ledger: Ledger) -> None:
    with pytest.raises(DataError, match="symbol"):
        store_dataset(
            home,
            ledger,
            sample_table(),
            schema=TEST_SCHEMA,
            provider="testprov",
            symbol="../x",
            dataset="trades",
            period="2025-01",
        )
    assert ledger.list_datasets() == []


def test_placing_never_replaces_a_file_that_appeared_meanwhile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    temp, target = tmp_path / "new.tmp", tmp_path / "2025-01.parquet"
    temp.write_bytes(b"new")
    target.write_bytes(b"old")
    with pytest.raises(DataError, match="already exists"):
        data_store._place(temp, target)

    def no_links(_src: Any, _dst: Any) -> None:
        raise OSError("hard links not supported (test)")

    monkeypatch.setattr("os.link", no_links)
    with pytest.raises(DataError, match="already exists"):
        data_store._place(temp, target)
    assert target.read_bytes() == b"old"
