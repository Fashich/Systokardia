"""Tests for the canonical table serialization and the content hash (ADR 0007 section 3)."""

from __future__ import annotations

import hashlib
import io
import math
import struct
from typing import Any

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from polars.testing import assert_frame_equal

from conftest import TEST_SCHEMA, sample_table
from systokardia.core import DataError
from systokardia.data import (
    COMPRESSIONS,
    TableSchema,
    canonical_order,
    content_hash,
    deserialize_table,
    serialize_table,
)
from systokardia.data.store import Compression

# A four-column schema for the known answers. Every value below is a test input.
KAT_SCHEMA = TableSchema.model_validate(
    {
        "name": "kat",
        "columns": [
            {"name": "t", "kind": "timestamp_us"},
            {"name": "v", "kind": "float64"},
            {"name": "s", "kind": "string", "nullable": True},
            {"name": "b", "kind": "bool", "nullable": True},
        ],
        "sort_key": ["t"],
    }
)
KAT_TABLE = pl.DataFrame(
    {"t": [2, 1], "v": [1.5, -0.0], "s": ["é", None], "b": [None, True]},
    schema={"t": pl.Int64, "v": pl.Float64, "s": pl.String, "b": pl.Boolean},
)
# The expected bytes, written out by hand from the format in systokardia.data.canonical.
# Rows are sorted by t, so the row with t = 1 comes first.
KAT_BYTES = b"".join(
    [
        bytes.fromhex("11000000") + b"systokardia-table",  # format tag
        bytes.fromhex("01000000"),  # normalization version 1
        bytes.fromhex("0200000000000000"),  # 2 rows
        bytes.fromhex("04000000"),  # 4 columns
        bytes.fromhex("01000000") + b"t" + bytes.fromhex("0c000000") + b"timestamp_us",
        bytes.fromhex("0101"),  # both present
        bytes.fromhex("0100000000000000") + bytes.fromhex("0200000000000000"),
        bytes.fromhex("01000000") + b"v" + bytes.fromhex("07000000") + b"float64",
        bytes.fromhex("0101"),
        bytes.fromhex("0000000000000080"),  # -0.0 keeps its sign bit
        bytes.fromhex("000000000000f83f"),  # 1.5
        bytes.fromhex("01000000") + b"s" + bytes.fromhex("06000000") + b"string",
        bytes.fromhex("0001"),  # null, then present
        bytes.fromhex("02000000") + "é".encode(),  # length-prefixed UTF-8
        bytes.fromhex("01000000") + b"b" + bytes.fromhex("04000000") + b"bool",
        bytes.fromhex("0100"),  # present, then null
        bytes.fromhex("01"),
    ]
)
KAT_DIGEST = "8fa73b93ebaad466f747e6ff1ee90fdc09c0b36c7d1a3a37d0fbaaa62cc9d923"
EMPTY_DIGEST = "d75a9e20ad2b1ee145f2c2cfc9368f213c464f9bc3557bf050e6c56a002dd3ed"
CANONICAL_NAN = 0x7FF8000000000000
DTYPES = {
    "timestamp_us": pl.Int64,
    "int64": pl.Int64,
    "float64": pl.Float64,
    "bool": pl.Boolean,
    "string": pl.String,
}


def test_known_answer_bytes() -> None:
    assert serialize_table(KAT_TABLE, KAT_SCHEMA) == KAT_BYTES


def test_known_answer_digest() -> None:
    assert hashlib.sha256(KAT_BYTES).hexdigest() == KAT_DIGEST
    assert content_hash(KAT_TABLE, KAT_SCHEMA) == KAT_DIGEST


def test_known_answer_for_an_empty_table() -> None:
    schema = TableSchema.model_validate(
        {"name": "e", "columns": [{"name": "i", "kind": "int64"}], "sort_key": ["i"]}
    )
    empty = pl.DataFrame({"i": []}, schema={"i": pl.Int64})
    assert content_hash(empty, schema) == EMPTY_DIGEST


def test_every_nan_is_written_the_same_way() -> None:
    quiet, payload = struct.unpack("<d", struct.pack("<Q", 0x7FF8000000000001))[0], math.nan
    assert math.isnan(quiet)
    table = KAT_TABLE.with_columns(v=pl.Series([quiet, -math.nan]))
    other = KAT_TABLE.with_columns(v=pl.Series([payload, math.nan]))
    assert content_hash(table, KAT_SCHEMA) == content_hash(other, KAT_SCHEMA)


def test_zero_and_negative_zero_differ() -> None:
    other = KAT_TABLE.with_columns(v=pl.Series([1.5, 0.0]))
    assert content_hash(other, KAT_SCHEMA) != KAT_DIGEST


def test_unnormalized_tables_are_refused() -> None:
    with pytest.raises(DataError, match="columns must be t, v, s, b"):
        serialize_table(KAT_TABLE.select("v", "t", "s", "b"), KAT_SCHEMA)
    with pytest.raises(DataError, match="column v must be Float64"):
        serialize_table(KAT_TABLE.with_columns(pl.col("v").cast(pl.Float32)), KAT_SCHEMA)


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (b"", "truncated"),
        (KAT_BYTES[:-1], "truncated"),
        (KAT_BYTES + b"\x00", "trailing bytes"),
        (bytes.fromhex("03000000") + b"abc" + KAT_BYTES[21:], "not a canonical table"),
        (KAT_BYTES[:21] + bytes.fromhex("02000000") + KAT_BYTES[25:], "normalization version 2"),
        (
            KAT_BYTES.replace(b"\x0c\x00\x00\x00timestamp_us", b"\x0c\x00\x00\x00timestamp_ns"),
            "kind",
        ),
        (KAT_BYTES.replace(b"\x00\x01\x02\x00\x00\x00", b"\x00\x02\x02\x00\x00\x00"), "validity"),
        (KAT_BYTES.replace(b"\x02\x00\x00\x00\xc3\xa9", b"\x02\x00\x00\x00\xff\xfe"), "UTF-8"),
    ],
)
def test_malformed_bytes_are_refused(data: bytes, message: str) -> None:
    with pytest.raises(DataError, match=message):
        deserialize_table(data)


def test_known_answer_round_trip() -> None:
    decoded = deserialize_table(KAT_BYTES)
    assert decoded.normalization_version == 1
    assert decoded.columns == (
        ("t", "timestamp_us"),
        ("v", "float64"),
        ("s", "string"),
        ("b", "bool"),
    )
    assert_frame_equal(decoded.frame, canonical_order(KAT_TABLE, KAT_SCHEMA))
    assert math.copysign(1.0, decoded.frame["v"][0]) == -1.0


# Reference implementation: one row at a time with struct, written from the format description
# and sharing no code with the production serializer.


def _float_bits(value: float) -> int:
    if math.isnan(value):
        return CANONICAL_NAN
    bits: int = struct.unpack("<q", struct.pack("<d", value))[0]
    return bits


def _sort_value(kind: str, value: Any) -> tuple[int, Any]:
    if value is None:
        return (1, 0)
    if kind == "float64":
        return (0, _float_bits(value))
    if kind == "string":
        return (0, value.encode("utf-8"))
    return (0, value)


def reference_serialize(rows: list[dict[str, Any]], schema: TableSchema) -> bytes:
    kinds = {c.name: c.kind for c in schema.columns}
    order = list(schema.sort_key) + [
        c.name for c in schema.columns if c.name not in schema.sort_key
    ]
    rows = sorted(rows, key=lambda r: [_sort_value(kinds[n], r[n]) for n in order])
    out = bytearray()

    def text(value: str) -> None:
        raw = value.encode("utf-8")
        out.extend(struct.pack("<I", len(raw)) + raw)

    text("systokardia-table")
    out.extend(struct.pack("<IQI", 1, len(rows), len(schema.columns)))
    for column in schema.columns:
        text(column.name)
        text(column.kind)
        values = [r[column.name] for r in rows]
        out.extend(bytes(0 if v is None else 1 for v in values))
        for v in values:
            if v is None:
                continue
            if column.kind in ("int64", "timestamp_us"):
                out.extend(struct.pack("<q", v))
            elif column.kind == "float64":
                out.extend(struct.pack("<q", _float_bits(v)))
            elif column.kind == "bool":
                out.extend(b"\x01" if v else b"\x00")
            else:
                text(v)
    return bytes(out)


def test_reference_agrees_with_the_known_answer() -> None:
    assert reference_serialize(KAT_TABLE.to_dicts(), KAT_SCHEMA) == KAT_BYTES


# Hypothesis strategies for TEST_SCHEMA rows. Generated values are test inputs only.
INT64 = st.integers(min_value=-(2**63), max_value=2**63 - 1)
ROWS = st.lists(
    st.fixed_dictionaries(
        {
            "time_us": INT64,
            "trade_id": st.integers(min_value=-5, max_value=5),
            "price": st.floats(),
            "qty": st.floats(allow_nan=False),
            "buyer_maker": st.none() | st.booleans(),
            "tag": st.none() | st.text(max_size=6),
        }
    ),
    max_size=12,
)


def frame_from_columns(rows: list[dict[str, Any]], schema: TableSchema) -> pl.DataFrame:
    """Code path 1: Polars built column by column."""
    return pl.DataFrame(
        {
            c.name: pl.Series(c.name, [r[c.name] for r in rows], dtype=DTYPES[c.kind])
            for c in schema.columns
        }
    )


def frame_through_parquet(
    rows: list[dict[str, Any]], schema: TableSchema, compression: Compression
) -> pl.DataFrame:
    """Code path 2: Arrow built row by row, written to Parquet, read back by Polars."""
    arrow_types: dict[str, pa.DataType] = {
        "timestamp_us": pa.int64(),
        "int64": pa.int64(),
        "float64": pa.float64(),
        "bool": pa.bool_(),
        "string": pa.large_string(),
    }
    arrow_schema = pa.schema([(c.name, arrow_types[c.kind]) for c in schema.columns])
    table = pa.Table.from_pylist(list(reversed(rows)), schema=arrow_schema)
    buffer = io.BytesIO()
    pq.write_table(table, buffer, compression=compression)
    buffer.seek(0)
    return pl.read_parquet(buffer)


@settings(max_examples=60, deadline=None)
@given(rows=ROWS, compression=st.sampled_from(COMPRESSIONS))
def test_two_code_paths_and_any_compression_give_one_hash(
    rows: list[dict[str, Any]], compression: Compression
) -> None:
    first = frame_from_columns(rows, TEST_SCHEMA)
    second = frame_through_parquet(rows, TEST_SCHEMA, compression)
    assert content_hash(first, TEST_SCHEMA) == content_hash(second, TEST_SCHEMA)


@settings(max_examples=60, deadline=None)
@given(rows=ROWS)
def test_serializer_matches_the_reference(rows: list[dict[str, Any]]) -> None:
    frame = frame_from_columns(rows, TEST_SCHEMA)
    assert serialize_table(frame, TEST_SCHEMA) == reference_serialize(rows, TEST_SCHEMA)


@settings(max_examples=60, deadline=None)
@given(rows=ROWS, data=st.data())
def test_row_order_does_not_change_the_hash(
    rows: list[dict[str, Any]], data: st.DataObject
) -> None:
    shuffled = data.draw(st.permutations(rows))
    assert content_hash(frame_from_columns(rows, TEST_SCHEMA), TEST_SCHEMA) == content_hash(
        frame_from_columns(shuffled, TEST_SCHEMA), TEST_SCHEMA
    )


VALUES = {
    "time_us": INT64,
    "trade_id": INT64,
    "price": st.floats(),
    "qty": st.floats(),
    "buyer_maker": st.none() | st.booleans(),
    "tag": st.none() | st.text(max_size=6),
}


def _same(kind: str, a: Any, b: Any) -> bool:
    if kind == "float64" and a is not None and b is not None:
        return _float_bits(a) == _float_bits(b)
    return bool(a == b) and type(a) is type(b)


@settings(max_examples=80, deadline=None)
@given(rows=ROWS.filter(bool), data=st.data())
def test_any_value_change_changes_the_hash(rows: list[dict[str, Any]], data: st.DataObject) -> None:
    index = data.draw(st.integers(min_value=0, max_value=len(rows) - 1))
    column = data.draw(st.sampled_from(list(TEST_SCHEMA.columns)))
    old = rows[index][column.name]
    new = data.draw(
        VALUES[column.name]
        .filter(lambda v: v is not None or column.nullable)
        .filter(lambda v: not _same(column.kind, v, old))
    )
    changed = [dict(r) for r in rows]
    changed[index][column.name] = new
    assert content_hash(frame_from_columns(rows, TEST_SCHEMA), TEST_SCHEMA) != content_hash(
        frame_from_columns(changed, TEST_SCHEMA), TEST_SCHEMA
    )


@settings(max_examples=40, deadline=None)
@given(rows=ROWS, data=st.data())
def test_column_order_changes_the_hash(rows: list[dict[str, Any]], data: st.DataObject) -> None:
    columns = data.draw(
        st.permutations(TEST_SCHEMA.columns).filter(lambda p: list(p) != list(TEST_SCHEMA.columns))
    )
    reordered = TEST_SCHEMA.model_copy(update={"columns": tuple(columns)})
    frame = frame_from_columns(rows, TEST_SCHEMA)
    assert content_hash(frame, TEST_SCHEMA) != content_hash(
        frame.select([c.name for c in columns]), reordered
    )


@settings(max_examples=60, deadline=None)
@given(rows=ROWS)
def test_serialization_round_trips(rows: list[dict[str, Any]]) -> None:
    frame = frame_from_columns(rows, TEST_SCHEMA)
    data = serialize_table(frame, TEST_SCHEMA)
    decoded = deserialize_table(data)
    assert decoded.columns == tuple((c.name, c.kind) for c in TEST_SCHEMA.columns)
    assert_frame_equal(decoded.frame, canonical_order(frame, TEST_SCHEMA))
    assert serialize_table(decoded.frame, TEST_SCHEMA) == data


def test_sample_table_hash_is_stable() -> None:
    table = sample_table()
    assert (
        content_hash(table, TEST_SCHEMA)
        == hashlib.sha256(reference_serialize(table.to_dicts(), TEST_SCHEMA)).hexdigest()
    )


def test_nulls_in_required_columns_are_refused() -> None:
    table = KAT_TABLE.with_columns(v=pl.Series([1.5, None], dtype=pl.Float64))
    with pytest.raises(DataError, match="column v has nulls"):
        serialize_table(table, KAT_SCHEMA)


def test_bool_bytes_other_than_zero_and_one_are_refused() -> None:
    with pytest.raises(DataError, match="bool values of column b"):
        deserialize_table(KAT_BYTES[:-1] + b"\x02")
