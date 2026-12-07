"""Write-once Parquet cache and dataset records (ADR 0007 sections 2, 3 and 6).

A file is written to a temporary name in its target folder, read back and checked against the
content hash, and only then moved into place. An existing file is never replaced, and placed
files are made read-only.
"""

from __future__ import annotations

import contextlib
import os
import re
import stat
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal, get_args

import polars as pl
import pyarrow.parquet as pq

from systokardia.core.errors import DataError
from systokardia.core.hashing import file_hash
from systokardia.data.canonical import content_hash
from systokardia.data.home import DataHome
from systokardia.data.normalize import NORMALIZATION_VERSION, TableSchema, normalize
from systokardia.ledger import DatasetInput, DatasetRecord, Ledger

Compression = Literal["none", "snappy", "gzip", "zstd", "lz4", "brotli"]
#: Parquet compressions accepted by the writer. The content hash does not depend on them.
COMPRESSIONS: tuple[Compression, ...] = get_args(Compression)
_SHA256 = re.compile(r"^[0-9a-fA-F]{64}$")
_CHECKSUM_LINE = re.compile(r"^([0-9a-fA-F]{64}) [ *](.+)$")


@dataclass(frozen=True)
class WrittenFile:
    """A Parquet file placed in the cache."""

    path: Path
    file_hash: str
    content_hash: str
    rows: int


def _read_back(path: Path) -> pl.DataFrame:
    return pl.read_parquet(path)


def _place(temp: Path, target: Path) -> None:
    """Move ``temp`` to ``target`` without ever replacing an existing file."""
    try:
        os.link(temp, target)
    except FileExistsError as exc:
        raise DataError(f"{target} already exists; cached files are never replaced") from exc
    except OSError:
        # No hard links on this file system. One writer at a time (ADR 0007 section 6) keeps
        # the gap between this check and the rename closed.
        if target.exists():
            raise DataError(f"{target} already exists; cached files are never replaced") from None
        os.replace(temp, target)


def write_parquet(
    frame: pl.DataFrame, target: Path, schema: TableSchema, *, compression: str = "zstd"
) -> WrittenFile:
    """Write a normalized table to ``target`` atomically and return its hashes.

    Raises:
        DataError: if ``frame`` is not normalized for ``schema``, ``target`` exists, the
            compression is unknown, or the written file does not read back to the same content.
    """
    if compression not in COMPRESSIONS:
        raise DataError(
            f"unknown compression {compression!r}; use one of {', '.join(COMPRESSIONS)}"
        )
    expected = content_hash(frame, schema)
    if target.exists():
        raise DataError(f"{target} already exists; cached files are never replaced")
    target.parent.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=".tmp")
    os.close(handle)
    temp = Path(name)
    try:
        try:
            pq.write_table(frame.to_arrow(), temp, compression=compression)
        except OSError as exc:
            raise DataError(f"cannot write {target}: {exc}") from exc
        with temp.open("r+b") as stream:
            os.fsync(stream.fileno())
        if content_hash(_read_back(temp), schema) != expected:
            raise DataError(f"{target} does not read back to the content that was written")
        digest = file_hash(temp)
        _place(temp, target)
    finally:
        with contextlib.suppress(FileNotFoundError):
            temp.unlink()
    target.chmod(stat.S_IREAD | stat.S_IRGRP | stat.S_IROTH)
    return WrittenFile(target, digest, expected, frame.height)


def verify_source(path: Path, expected: str) -> str:
    """Return the SHA-256 of a downloaded file after checking it against the provider checksum.

    Raises:
        DataError: if ``expected`` is not a SHA-256 digest or the file does not match it.
    """
    if not _SHA256.fullmatch(expected):
        raise DataError(f"expected checksum {expected!r} is not a SHA-256 digest")
    actual = file_hash(path)
    if actual != expected.lower():
        raise DataError(
            f"{path.name} does not match its checksum: got {actual}, expected {expected.lower()}"
        )
    return actual


def parse_checksum(text: str, filename: str) -> str:
    """Return the digest for ``filename`` from a ``sha256sum`` style checksum file.

    Raises:
        DataError: if the file names ``filename`` never or more than once.
    """
    found = [
        match.group(1).lower()
        for line in text.splitlines()
        if (match := _CHECKSUM_LINE.match(line.strip())) and match.group(2) == filename
    ]
    if not found:
        raise DataError(f"no checksum for {filename}")
    if len(found) > 1:
        raise DataError(f"more than one checksum for {filename}")
    return found[0]


def store_dataset(
    home: DataHome,
    ledger: Ledger,
    frame: pl.DataFrame,
    *,
    schema: TableSchema,
    provider: str,
    symbol: str,
    dataset: str,
    period: str,
    source_hashes: Mapping[str, str] | None = None,
    compression: str = "zstd",
    now: datetime | None = None,
) -> DatasetRecord:
    """Normalize ``frame``, write it to the cache and record it in the ledger.

    The file is written first, so a recorded dataset always has its file. If recording fails,
    the file stays and a later ``data ls`` shows it without a record.
    Rebuilding an identical file after it was lost returns the earlier record and adds none.

    Raises:
        DataError: if a name, the table or the write is refused.
    """
    target = home.parquet_path(provider, symbol, dataset, period)
    normalized, report = normalize(frame, schema)
    written = write_parquet(normalized, target, schema, compression=compression)
    return ledger.record_dataset(
        DatasetInput(
            provider=provider,
            symbol=symbol,
            dataset=dataset,
            period=period,
            source_hashes=dict(source_hashes or {}),
            file_hash=written.file_hash,
            content_hash=written.content_hash,
            row_count=written.rows,
            table_schema=schema.describe(),
            normalization_version=NORMALIZATION_VERSION,
            report=report.model_dump(mode="json"),
        ),
        now=now,
    )
