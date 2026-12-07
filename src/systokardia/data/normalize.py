"""The normalization contract for cached tables (ADR 0007 section 4).

Every cached table follows a :class:`TableSchema`. Normalization fixes the column order and the
column types and checks for nulls. It never sorts, drops or repairs rows: duplicates, gaps and
rows out of order are counted in a :class:`NormalizationReport` instead.

Column kinds and their storage:

- ``timestamp_us``: int64 microseconds since the Unix epoch, UTC.
- ``int64``: int64, for ids.
- ``float64``: float64, for prices and quantities, as delivered.
- ``bool`` and ``string`` (UTF-8): as delivered.

Changing these rules or the canonical serialization means raising ``NORMALIZATION_VERSION``.
"""

from __future__ import annotations

from typing import Any, Literal, Self

import polars as pl
from pydantic import BaseModel, ConfigDict, Field, model_validator

from systokardia.core.errors import DataError

NORMALIZATION_VERSION = 1

ColumnKind = Literal["timestamp_us", "int64", "float64", "bool", "string"]
TimeUnit = Literal["s", "ms", "us", "ns"]

#: Polars type of each column kind after normalization.
STORAGE_TYPES: dict[str, pl.DataType] = {
    "timestamp_us": pl.Int64(),
    "int64": pl.Int64(),
    "float64": pl.Float64(),
    "bool": pl.Boolean(),
    "string": pl.String(),
}
_PER_UNIT = {"s": 1_000_000, "ms": 1_000, "us": 1}
_INT64_MAX = 2**63 - 1
_KEY_KINDS = ("timestamp_us", "int64", "string")


class ColumnSpec(BaseModel):
    """One column of a table schema."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(pattern=r"^[a-z][a-z0-9_]{0,63}$")
    kind: ColumnKind
    nullable: bool = False


class TableSchema(BaseModel):
    """Columns in their fixed order, the row sort key, and optional id and time columns.

    The sort key orders rows for the content hash. Its columns must be non-nullable and must
    not be floats, so the order is well defined.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]{0,63}$")
    columns: tuple[ColumnSpec, ...] = Field(min_length=1)
    sort_key: tuple[str, ...] = Field(min_length=1)
    id_column: str | None = None
    time_column: str | None = None

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        seen: set[str] = set()
        for spec in self.columns:
            if spec.name in seen:
                raise ValueError(f"duplicate column {spec.name}")
            seen.add(spec.name)
        if len(set(self.sort_key)) != len(self.sort_key):
            raise ValueError("sort key repeats a column")
        for name in self.sort_key:
            spec = self._find(name, "sort key column")
            if spec.kind not in _KEY_KINDS:
                raise ValueError(f"sort key column {name} must not be {spec.kind}")
            if spec.nullable:
                raise ValueError(f"sort key column {name} must not be nullable")
        if self.id_column is not None and self._find(self.id_column, "id column").kind != "int64":
            raise ValueError(f"id column {self.id_column} must be int64")
        if (
            self.time_column is not None
            and self._find(self.time_column, "time column").kind != "timestamp_us"
        ):
            raise ValueError(f"time column {self.time_column} must be timestamp_us")
        return self

    def _find(self, name: str, role: str) -> ColumnSpec:
        for spec in self.columns:
            if spec.name == name:
                return spec
        raise ValueError(f"{role} {name} is not in the schema")

    def column(self, name: str) -> ColumnSpec:
        """Return the column called ``name``."""
        return self._find(name, "column")

    @property
    def names(self) -> list[str]:
        """Column names in schema order."""
        return [spec.name for spec in self.columns]

    def describe(self) -> dict[str, Any]:
        """Return the schema as plain JSON data, for the ledger."""
        return self.model_dump(mode="json")


class NormalizationReport(BaseModel):
    """What normalization found. Nothing listed here was changed in the table."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    rows: int
    duplicate_keys: int
    out_of_order: int
    id_column: str | None
    id_gaps: int
    missing_ids: int
    null_counts: dict[str, int]
    empty_columns: tuple[str, ...]
    time_min_us: int | None
    time_max_us: int | None

    def warnings(self) -> list[str]:
        """Human-readable findings, empty when there is nothing to report."""
        found: list[str] = []
        if self.duplicate_keys:
            found.append(
                f"{_rows(self.duplicate_keys)} "
                f"{'repeats' if self.duplicate_keys == 1 else 'repeat'} an earlier sort key"
            )
        if self.out_of_order:
            verb = "is" if self.out_of_order == 1 else "are"
            found.append(f"{_rows(self.out_of_order)} {verb} out of order")
        if self.id_gaps:
            found.append(
                f"{self.missing_ids} missing {self.id_column} "
                f"value{'' if self.missing_ids == 1 else 's'} in {self.id_gaps} "
                f"gap{'' if self.id_gaps == 1 else 's'}"
            )
        found.extend(f"column {name} is empty" for name in self.empty_columns)
        return found


def _rows(count: int) -> str:
    return f"{count} row{'' if count == 1 else 's'}"


def timestamps_to_us(series: pl.Series, unit: TimeUnit) -> pl.Series:
    """Convert integer timestamps in ``unit`` to int64 microseconds, exactly.

    Raises:
        DataError: for an unknown unit, non-integer values, values that would overflow int64,
            or nanoseconds that are not whole microseconds.
    """
    if unit not in (*_PER_UNIT, "ns"):
        raise DataError(f"unknown timestamp unit {unit!r}")
    if not series.dtype.is_integer():
        raise DataError(f"timestamps in {series.name} must be integers, got {series.dtype}")
    values = _to_int64(series)
    if unit == "ns":
        if (values % 1_000 != 0).any():
            raise DataError(f"timestamps in {series.name} are not whole microseconds")
        return (values // 1_000).alias(series.name)
    factor = _PER_UNIT[unit]
    limit = _INT64_MAX // factor
    if ((values > limit) | (values < -limit)).any():
        raise DataError(f"timestamps in {series.name} are out of range for int64 microseconds")
    return (values * factor).alias(series.name)


def _to_int64(series: pl.Series) -> pl.Series:
    try:
        return series.cast(pl.Int64, strict=True)
    except pl.exceptions.InvalidOperationError as exc:
        raise DataError(f"{series.name} cannot be stored as int64: {exc}") from exc


def _convert(series: pl.Series, spec: ColumnSpec) -> pl.Series:
    dtype = series.dtype
    if spec.kind == "timestamp_us":
        if isinstance(dtype, pl.Datetime):
            if dtype.time_zone != "UTC":
                raise DataError(f"{spec.name} must be UTC, got {dtype}")
            return timestamps_to_us(series.cast(pl.Int64), dtype.time_unit)
        if dtype.is_integer():
            return _to_int64(series)
    elif spec.kind == "int64":
        if dtype.is_integer():
            return _to_int64(series)
    elif spec.kind == "float64":
        if dtype in (pl.Float64, pl.Float32):
            return series.cast(pl.Float64)
    elif dtype == STORAGE_TYPES[spec.kind]:
        return series
    raise DataError(f"{spec.name} must be {spec.kind}, got {dtype}")


def normalize(frame: pl.DataFrame, schema: TableSchema) -> tuple[pl.DataFrame, NormalizationReport]:
    """Bring ``frame`` to the contract of ``schema`` and report what was found.

    Columns are put in schema order and stored in their contract types. Rows stay in the order
    given.

    Raises:
        DataError: for missing or unexpected columns, types that cannot be stored without loss,
            non-UTC datetimes, or nulls in a column that is not nullable.
    """
    missing = [name for name in schema.names if name not in frame.columns]
    if missing:
        raise DataError(f"missing columns: {', '.join(missing)}")
    extra = [name for name in frame.columns if name not in schema.names]
    if extra:
        raise DataError(f"unexpected columns: {', '.join(extra)}")
    converted: list[pl.Series] = []
    for spec in schema.columns:
        series = _convert(frame[spec.name], spec)
        nulls = series.null_count()
        if nulls and not spec.nullable:
            raise DataError(
                f"{spec.name} has {nulls} null value{'' if nulls == 1 else 's'} but is not nullable"
            )
        converted.append(series)
    normalized = pl.DataFrame(converted)
    return normalized, _report(normalized, schema)


def _out_of_order(frame: pl.DataFrame, key: tuple[str, ...]) -> int:
    """Rows whose sort key is smaller than the key of the row before them."""
    if frame.height < 2:
        return 0

    def pairs(name: str) -> tuple[pl.Series, pl.Series]:
        column = frame[name]
        previous, current = column.slice(0, frame.height - 1), column.slice(1)
        return current < previous, current == previous

    less, equal = pairs(key[0])
    for name in key[1:]:
        lower, same = pairs(name)
        less, equal = less | (equal & lower), equal & same
    return int(less.sum())


def _report(frame: pl.DataFrame, schema: TableSchema) -> NormalizationReport:
    rows = frame.height
    gaps = missing_ids = 0
    if schema.id_column is not None and rows > 1:
        # Int128 so the step between the smallest and largest int64 id cannot overflow.
        step = pl.col(schema.id_column).unique().sort().cast(pl.Int128).diff().drop_nulls()
        found = frame.select(gaps=(step > 1).sum(), missing=(step - 1).filter(step > 1).sum()).row(
            0
        )
        gaps, missing_ids = int(found[0]), int(found[1])
    nullable = [spec.name for spec in schema.columns if spec.nullable]
    null_counts = {name: frame[name].null_count() for name in nullable}
    time_min = time_max = None
    if schema.time_column is not None and rows:
        times = frame[schema.time_column]
        time_min, time_max = int(times.min()), int(times.max())  # type: ignore[arg-type]
    return NormalizationReport(
        rows=rows,
        duplicate_keys=rows - frame.select(schema.sort_key).unique().height,
        out_of_order=_out_of_order(frame, schema.sort_key),
        id_column=schema.id_column,
        id_gaps=gaps,
        missing_ids=missing_ids,
        null_counts=null_counts,
        empty_columns=tuple(n for n in nullable if rows and null_counts[n] == rows),
        time_min_us=time_min,
        time_max_us=time_max,
    )
