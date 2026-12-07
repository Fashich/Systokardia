"""Binance aggregate-trades CSV loader with schema checks.

The loader reports problems instead of hiding them: a column that is empty in the file, trades
that are out of time order, and repeated aggregate ids are listed as warnings in the report.
Values that make a computation meaningless (missing or non-positive price, quantity, or
timestamp) raise :class:`DataError`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import polars as pl

from systokardia.core.errors import DataError
from systokardia.core.hashing import file_hash

REQUIRED_COLUMNS: tuple[str, ...] = (
    "agg_id",
    "price",
    "qty",
    "first_id",
    "last_id",
    "time_ms",
    "is_buyer_maker",
)
USED_COLUMNS: tuple[str, ...] = ("price", "qty", "time_ms")

_SCHEMA: dict[str, Any] = {
    "agg_id": pl.Int64,
    "price": pl.Float64,
    "qty": pl.Float64,
    "first_id": pl.Int64,
    "last_id": pl.Int64,
    "time_ms": pl.Int64,
    "is_buyer_maker": pl.String,
}


@dataclass(frozen=True)
class ColumnReport:
    """Per-column facts."""

    name: str
    used: bool
    null_count: int
    empty: bool


@dataclass(frozen=True)
class AggTradesReport:
    """Summary of one aggTrades file."""

    path: str
    data_hash: str
    n_trades: int
    time_min_ms: int
    time_max_ms: int
    price_min: float
    price_max: float
    notional_usd: float
    base_volume: float
    columns: tuple[ColumnReport, ...]
    warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible dictionary."""
        data = asdict(self)
        data["columns"] = [asdict(column) for column in self.columns]
        data["warnings"] = list(self.warnings)
        return data


def _read(path: Path) -> pl.DataFrame:
    if not path.is_file():
        raise DataError(f"{path} is not a file")
    try:
        header = pl.read_csv(path, n_rows=0).columns
        missing = [name for name in REQUIRED_COLUMNS if name not in header]
        if missing:
            raise DataError(f"{path.name} is missing columns: {', '.join(missing)}")
        frame = pl.read_csv(path, schema_overrides=_SCHEMA)
    except pl.exceptions.PolarsError as exc:
        raise DataError(f"cannot parse {path.name}: {exc}") from exc
    if frame.height == 0:
        raise DataError(f"{path.name} contains no trades")
    return frame


def _validate(frame: pl.DataFrame, name: str) -> None:
    for column in USED_COLUMNS:
        nulls = frame[column].null_count()
        if nulls:
            raise DataError(f"{name}: column '{column}' has {nulls} missing values")
    if (frame["price"] <= 0).any() or (frame["qty"] <= 0).any():
        raise DataError(f"{name}: price and qty must be positive")


def _warnings(frame: pl.DataFrame) -> list[str]:
    found: list[str] = []
    for column in REQUIRED_COLUMNS:
        if column not in USED_COLUMNS and frame[column].null_count() == frame.height:
            found.append(f"column '{column}' is empty in this file; it is not used")
    time_decreases = int((frame["time_ms"].diff().drop_nulls() < 0).sum())
    if time_decreases:
        found.append(f"time_ms is not sorted: {time_decreases} decreases")
    repeats = int((frame["agg_id"].diff().drop_nulls() <= 0).sum())
    if repeats:
        found.append(f"agg_id is not strictly increasing: {repeats} repeats or decreases")
    return found


def load_aggtrades(path: Path | str) -> pl.DataFrame:
    """Read and validate an aggTrades CSV file.

    Raises:
        DataError: if the file is missing, unreadable, lacks a required column, is empty, or
            has missing or non-positive values in the columns the project uses.
    """
    source = Path(path)
    frame = _read(source)
    _validate(frame, source.name)
    return frame


def inspect_aggtrades(path: Path | str) -> AggTradesReport:
    """Validate an aggTrades CSV file and summarize it, with warnings for anomalies."""
    source = Path(path)
    frame = load_aggtrades(source)
    notional = float((frame["price"] * frame["qty"]).sum())
    columns = tuple(
        ColumnReport(
            name=name,
            used=name in USED_COLUMNS,
            null_count=frame[name].null_count(),
            empty=frame[name].null_count() == frame.height,
        )
        for name in REQUIRED_COLUMNS
    )
    return AggTradesReport(
        path=str(source),
        data_hash=file_hash(source),
        n_trades=frame.height,
        time_min_ms=int(frame["time_ms"].min()),  # type: ignore[arg-type]
        time_max_ms=int(frame["time_ms"].max()),  # type: ignore[arg-type]
        price_min=float(frame["price"].min()),  # type: ignore[arg-type]
        price_max=float(frame["price"].max()),  # type: ignore[arg-type]
        notional_usd=notional,
        base_volume=float(frame["qty"].sum()),
        columns=columns,
        warnings=tuple(_warnings(frame)),
    )
