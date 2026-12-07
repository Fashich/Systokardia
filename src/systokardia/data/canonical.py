"""Canonical serialization of a normalized table and its content hash (ADR 0007 section 3).

The content hash identifies a dataset by its values alone. It does not depend on the Parquet
writer, the compression or the row order of the input.

Byte format, normalization version 1. Every integer is little-endian; ``text`` means a u32 byte
length followed by UTF-8 bytes.

1. Header: text ``systokardia-table``, u32 normalization version, u64 row count, u32 column
   count.
2. Rows are sorted by the schema's sort key, then by every other column in schema order,
   ascending, nulls last. Strings compare by UTF-8 bytes, booleans as false before true, and
   floats by the signed int64 value of their canonical bits, so every row has one place.
3. Then each column in schema order: text name, text kind, one validity byte per row (1 for a
   value, 0 for null), then the values that are present, in row order:

   - ``int64`` and ``timestamp_us``: 8 bytes, two's complement.
   - ``float64``: 8 bytes, IEEE 754 binary64. Every NaN is written as ``0x7FF8000000000000``;
     the sign of zero is kept.
   - ``bool``: 1 byte, 0 or 1.
   - ``string``: text.

The content hash is the SHA-256 of these bytes.
"""

from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import polars as pl

from systokardia.core.errors import DataError
from systokardia.data.normalize import NORMALIZATION_VERSION, STORAGE_TYPES, TableSchema

FORMAT_TAG = "systokardia-table"
CANONICAL_NAN_BITS = 0x7FF8000000000000
_INTEGER_KINDS = ("int64", "timestamp_us")
_ROW = "__row"


@dataclass(frozen=True)
class DecodedTable:
    """A table read back from its canonical bytes."""

    normalization_version: int
    columns: tuple[tuple[str, str], ...]
    frame: pl.DataFrame


def _check(frame: pl.DataFrame, schema: TableSchema) -> None:
    if frame.columns != schema.names:
        raise DataError(
            f"columns must be {', '.join(schema.names)}, got {', '.join(frame.columns)}"
        )
    for spec in schema.columns:
        dtype = frame[spec.name].dtype
        if dtype != STORAGE_TYPES[spec.kind]:
            raise DataError(f"column {spec.name} must be {STORAGE_TYPES[spec.kind]}, got {dtype}")
        if not spec.nullable and frame[spec.name].null_count():
            raise DataError(f"column {spec.name} has nulls but is not nullable")


def _float_bits(values: npt.NDArray[np.float64]) -> npt.NDArray[np.int64]:
    bits = values.astype("<f8").view("<i8").copy()
    bits[np.isnan(values)] = CANONICAL_NAN_BITS
    return bits


def _sortable(series: pl.Series) -> pl.Series:
    """Floats as their canonical bits, so the order is total; other columns as they are."""
    if series.dtype != pl.Float64:
        return series
    bits = pl.Series(series.name, _float_bits(series.fill_null(0.0).to_numpy()))
    return (
        pl.DataFrame({"null": series.is_null(), "bits": bits})
        .select(pl.when(pl.col("null")).then(None).otherwise(pl.col("bits")))
        .to_series()
        .alias(series.name)
    )


def canonical_order(frame: pl.DataFrame, schema: TableSchema) -> pl.DataFrame:
    """Return ``frame`` with its rows in canonical order.

    Raises:
        DataError: if ``frame`` does not follow the normalized layout of ``schema``.
    """
    _check(frame, schema)
    order = [*schema.sort_key, *(name for name in schema.names if name not in schema.sort_key)]
    keys = pl.DataFrame([_sortable(frame[name]) for name in order]).with_row_index(_ROW)
    rows = keys.sort(order, nulls_last=True, maintain_order=True)[_ROW]
    return frame.select(pl.all().gather(rows))


def _text(value: str) -> bytes:
    raw = value.encode("utf-8")
    return struct.pack("<I", len(raw)) + raw


def _values(series: pl.Series, kind: str) -> bytes:
    present = series.drop_nulls()
    if kind in _INTEGER_KINDS:
        return present.to_numpy().astype("<i8").tobytes()
    if kind == "float64":
        return _float_bits(present.to_numpy()).tobytes()
    if kind == "bool":
        return present.cast(pl.UInt8).to_numpy().astype("u1").tobytes()
    return b"".join(_text(value) for value in present.to_list())


def serialize_table(frame: pl.DataFrame, schema: TableSchema) -> bytes:
    """Return the canonical bytes of a normalized table.

    Raises:
        DataError: if ``frame`` does not follow the normalized layout of ``schema``.
    """
    ordered = canonical_order(frame, schema)
    parts = [
        _text(FORMAT_TAG),
        struct.pack("<IQI", NORMALIZATION_VERSION, ordered.height, len(schema.columns)),
    ]
    for spec in schema.columns:
        series = ordered[spec.name]
        parts.append(_text(spec.name) + _text(spec.kind))
        parts.append(series.is_not_null().cast(pl.UInt8).to_numpy().astype("u1").tobytes())
        parts.append(_values(series, spec.kind))
    return b"".join(parts)


def content_hash(frame: pl.DataFrame, schema: TableSchema) -> str:
    """Return the SHA-256 hex digest of the canonical bytes of a normalized table."""
    return hashlib.sha256(serialize_table(frame, schema)).hexdigest()


class _Reader:
    def __init__(self, data: bytes) -> None:
        self.data = data
        self.pos = 0

    def take(self, size: int) -> bytes:
        end = self.pos + size
        if end > len(self.data):
            raise DataError("canonical table is truncated")
        chunk = self.data[self.pos : end]
        self.pos = end
        return chunk

    def number(self, fmt: str) -> int:
        value: int = struct.unpack(fmt, self.take(struct.calcsize(fmt)))[0]
        return value

    def text(self) -> str:
        raw = self.take(self.number("<I"))
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise DataError(f"canonical table holds text that is not valid UTF-8: {exc}") from exc


def _read_column(reader: _Reader, rows: int) -> tuple[pl.Series, str]:
    name, kind = reader.text(), reader.text()
    if kind not in STORAGE_TYPES:
        raise DataError(f"canonical table has unknown column kind {kind!r}")
    validity = np.frombuffer(reader.take(rows), dtype="u1")
    if (validity > 1).any():
        raise DataError(f"validity bytes of column {name} must be 0 or 1")
    present = int(validity.sum())
    values: object
    if kind in _INTEGER_KINDS:
        values = np.frombuffer(reader.take(8 * present), dtype="<i8")
    elif kind == "float64":
        values = np.frombuffer(reader.take(8 * present), dtype="<i8").view("<f8")
    elif kind == "bool":
        raw = np.frombuffer(reader.take(present), dtype="u1")
        if (raw > 1).any():
            raise DataError(f"bool values of column {name} must be 0 or 1")
        values = raw.astype(bool)
    else:
        values = [reader.text() for _ in range(present)]
    dtype = STORAGE_TYPES[kind]
    series = pl.Series(name, values, dtype=dtype)
    if present < rows:
        series = pl.Series(name, [None] * rows, dtype=dtype).scatter(
            np.flatnonzero(validity), series
        )
    return series, kind


def deserialize_table(data: bytes) -> DecodedTable:
    """Read canonical bytes back into a table, in canonical row order.

    Raises:
        DataError: if the bytes are not a complete canonical table of a supported version.
    """
    reader = _Reader(data)
    if reader.text() != FORMAT_TAG:
        raise DataError("bytes are not a canonical table")
    version = reader.number("<I")
    if version != NORMALIZATION_VERSION:
        raise DataError(
            f"normalization version {version} is not supported "
            f"(this build reads version {NORMALIZATION_VERSION})"
        )
    rows, count = reader.number("<Q"), reader.number("<I")
    columns = [_read_column(reader, rows) for _ in range(count)]
    if reader.pos != len(data):
        raise DataError("canonical table has trailing bytes")
    kinds = tuple((series.name, kind) for series, kind in columns)
    return DecodedTable(version, kinds, pl.DataFrame([series for series, _ in columns]))
