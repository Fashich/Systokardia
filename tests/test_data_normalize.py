"""Tests for the normalization contract and report (ADR 0007 section 4)."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import polars as pl
import pytest
from pydantic import ValidationError

from conftest import TEST_SCHEMA, sample_table
from systokardia.core import DataError
from systokardia.data import (
    NORMALIZATION_VERSION,
    ColumnSpec,
    TableSchema,
    normalize,
    timestamps_to_us,
)


def test_normalization_version_is_pinned() -> None:
    assert NORMALIZATION_VERSION == 1


def test_clean_table_passes_unchanged() -> None:
    table = sample_table()
    normalized, report = normalize(table, TEST_SCHEMA)
    assert normalized.equals(table, null_equal=True)
    assert report.rows == 3
    assert (report.duplicate_keys, report.out_of_order, report.id_gaps) == (0, 0, 0)
    assert report.missing_ids == 0
    assert report.null_counts == {"buyer_maker": 1, "tag": 1}
    assert report.empty_columns == ()
    assert (report.time_min_us, report.time_max_us) == (1_000_000, 3_000_000)
    assert report.warnings() == []


def test_columns_are_put_in_schema_order() -> None:
    table = sample_table()
    shuffled = table.select(list(reversed(table.columns)))
    normalized, _ = normalize(shuffled, TEST_SCHEMA)
    assert normalized.columns == [c.name for c in TEST_SCHEMA.columns]


def test_missing_and_extra_columns_are_refused() -> None:
    with pytest.raises(DataError, match="missing columns: tag"):
        normalize(sample_table().drop("tag"), TEST_SCHEMA)
    with pytest.raises(DataError, match="unexpected columns: extra"):
        normalize(sample_table().with_columns(extra=pl.lit(1)), TEST_SCHEMA)


def test_problems_are_reported_and_never_repaired() -> None:
    # Test input: a repeated key, a row out of order and a missing trade id.
    table = pl.DataFrame(
        {
            "time_us": [1, 1, 3, 2],
            "trade_id": [1, 1, 4, 2],
            "price": [1.0, 1.0, 2.0, 3.0],
            "qty": [1.0, 1.0, 1.0, 1.0],
            "buyer_maker": [None, None, None, None],
            "tag": ["x", "x", "y", "z"],
        },
        schema_overrides={"buyer_maker": pl.Boolean},
    )
    normalized, report = normalize(table, TEST_SCHEMA)
    assert normalized["trade_id"].to_list() == [1, 1, 4, 2]
    assert report.duplicate_keys == 1
    assert report.out_of_order == 1
    assert (report.id_gaps, report.missing_ids) == (1, 1)
    assert report.empty_columns == ("buyer_maker",)
    assert report.warnings() == [
        "1 row repeats an earlier sort key",
        "1 row is out of order",
        "1 missing trade_id value in 1 gap",
        "column buyer_maker is empty",
    ]


def test_empty_table_reports_zero_rows() -> None:
    _, report = normalize(sample_table().head(0), TEST_SCHEMA)
    assert report.rows == 0
    assert (report.time_min_us, report.time_max_us) == (None, None)
    assert report.empty_columns == ()


def test_out_of_order_uses_the_whole_sort_key() -> None:
    table = sample_table().with_columns(
        time_us=pl.lit(5, dtype=pl.Int64), trade_id=pl.Series([3, 2, 1])
    )
    _, report = normalize(table, TEST_SCHEMA)
    assert report.out_of_order == 2


def test_utc_datetimes_become_microseconds() -> None:
    moments = [datetime(2025, 1, 1, tzinfo=UTC), datetime(2025, 1, 1, 0, 0, 1, tzinfo=UTC)]
    table = (
        sample_table()
        .head(2)
        .with_columns(time_us=pl.Series(moments, dtype=pl.Datetime("ms", "UTC")))
    )
    normalized, _ = normalize(table, TEST_SCHEMA)
    assert normalized["time_us"].dtype == pl.Int64
    assert normalized["time_us"].to_list() == [1_735_689_600_000_000, 1_735_689_601_000_000]


@pytest.mark.parametrize("zone", [None, "Europe/Amsterdam"], ids=["naive", "local"])
def test_non_utc_datetimes_are_refused(zone: str | None) -> None:
    moments = pl.Series([datetime(2025, 1, 1)] * 3).cast(pl.Datetime("us"))
    if zone is not None:
        moments = moments.dt.replace_time_zone(zone)
    with pytest.raises(DataError, match="time_us must be UTC"):
        normalize(sample_table().with_columns(time_us=moments), TEST_SCHEMA)


def test_narrow_integers_are_widened() -> None:
    table = sample_table().with_columns(pl.col("trade_id").cast(pl.UInt16))
    normalized, _ = normalize(table, TEST_SCHEMA)
    assert normalized["trade_id"].dtype == pl.Int64


def test_integers_that_do_not_fit_are_refused() -> None:
    table = sample_table().with_columns(trade_id=pl.Series([2**63, 1, 2], dtype=pl.UInt64))
    with pytest.raises(DataError, match="trade_id cannot be stored as int64"):
        normalize(table, TEST_SCHEMA)


def test_float32_is_widened_and_text_is_refused() -> None:
    normalized, _ = normalize(
        sample_table().with_columns(pl.col("qty").cast(pl.Float32)), TEST_SCHEMA
    )
    assert normalized["qty"].dtype == pl.Float64
    with pytest.raises(DataError, match="price must be float64, got String"):
        normalize(sample_table().with_columns(pl.col("price").cast(pl.String)), TEST_SCHEMA)


@pytest.mark.parametrize(
    ("column", "values"),
    [("buyer_maker", [1, 0, 1]), ("tag", [1, 2, 3]), ("trade_id", [1.0, 2.0, 3.0])],
)
def test_wrong_types_are_refused(column: str, values: list[Any]) -> None:
    table = sample_table().with_columns(pl.Series(column, values))
    with pytest.raises(DataError, match=f"{column} must be"):
        normalize(table, TEST_SCHEMA)


def test_nulls_in_required_columns_are_refused() -> None:
    table = sample_table().with_columns(price=pl.Series([1.0, None, 2.0]))
    with pytest.raises(DataError, match="price has 1 null"):
        normalize(table, TEST_SCHEMA)


@pytest.mark.parametrize(
    ("unit", "values", "expected"),
    [
        ("s", [1, 2], [1_000_000, 2_000_000]),
        ("ms", [1_735_689_600_000], [1_735_689_600_000_000]),
        ("us", [1_735_689_600_000_000], [1_735_689_600_000_000]),
        ("ns", [1_735_689_600_000_000_000], [1_735_689_600_000_000]),
    ],
)
def test_timestamps_to_us(unit: Any, values: list[int], expected: list[int]) -> None:
    result = timestamps_to_us(pl.Series("t", values), unit)
    assert result.dtype == pl.Int64
    assert result.to_list() == expected
    assert result.name == "t"


def test_sub_microsecond_timestamps_are_refused() -> None:
    with pytest.raises(DataError, match="not whole microseconds"):
        timestamps_to_us(pl.Series("t", [1_500]), "ns")


def test_timestamps_that_overflow_are_refused() -> None:
    with pytest.raises(DataError, match="out of range"):
        timestamps_to_us(pl.Series("t", [2**62]), "s")


def test_timestamps_must_be_integers() -> None:
    with pytest.raises(DataError, match="integer"):
        timestamps_to_us(pl.Series("t", [1.5]), "ms")


def test_unknown_unit_is_refused() -> None:
    with pytest.raises(DataError, match="unknown timestamp unit"):
        timestamps_to_us(pl.Series("t", [1]), "minutes")  # type: ignore[arg-type]


def _schema(**overrides: Any) -> TableSchema:
    data: dict[str, Any] = {
        "name": "test",
        "columns": [
            {"name": "t", "kind": "timestamp_us"},
            {"name": "i", "kind": "int64"},
            {"name": "x", "kind": "float64"},
            {"name": "s", "kind": "string", "nullable": True},
        ],
        "sort_key": ["t"],
    }
    data.update(overrides)
    return TableSchema.model_validate(data)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"sort_key": []}, "at least 1"),
        ({"sort_key": ["nope"]}, "sort key column nope is not in the schema"),
        ({"sort_key": ["x"]}, "sort key column x must not be float64"),
        ({"sort_key": ["s"]}, "sort key column s must not be nullable"),
        ({"sort_key": ["t", "t"]}, "sort key repeats"),
        ({"id_column": "x"}, "id column x must be int64"),
        ({"id_column": "nope"}, "id column nope is not in the schema"),
        ({"time_column": "i"}, "time column i must be timestamp_us"),
        ({"columns": [{"name": "t", "kind": "timestamp_us"}] * 2}, "duplicate column t"),
        ({"columns": [{"name": "Bad Name", "kind": "int64"}], "sort_key": ["Bad Name"]}, "pattern"),
        ({"columns": [{"name": "t", "kind": "decimal"}]}, "kind"),
    ],
)
def test_schema_is_validated(overrides: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        _schema(**overrides)


def test_schema_description_is_plain_data() -> None:
    schema = _schema(id_column="i", time_column="t")
    assert schema.describe() == {
        "name": "test",
        "columns": [
            {"name": "t", "kind": "timestamp_us", "nullable": False},
            {"name": "i", "kind": "int64", "nullable": False},
            {"name": "x", "kind": "float64", "nullable": False},
            {"name": "s", "kind": "string", "nullable": True},
        ],
        "sort_key": ["t"],
        "id_column": "i",
        "time_column": "t",
    }
    assert schema.column("x") == ColumnSpec(name="x", kind="float64")
