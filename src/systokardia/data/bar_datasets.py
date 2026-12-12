"""Bar datasets: bars built over a range of cached trade months and stored per month.

One build reads the source months in order as one stream, so the builder state (an open bar,
the tick imbalance expectations, the tick rule sign) carries across month boundaries. A bar
that spans two months stays whole.

The identity of a bar dataset is the SHA-256 of the canonical JSON of the bar config, the
ordered list of source months with their content hashes, and the range. Its name is
``bars-<kind>-<first 8 hex of the identity>``, under the provider and symbol of the source.
Bars of synthetic trades are synthetic too: the name gets the ``synthetic-`` prefix and the
records are marked. The bars are stored one Parquet file per month, by the UTC month of their
close time, each with a dataset record whose provenance carries the identity, config, sources
and report. A month of the range in which no bar closed gets an empty table, so every month has
a record.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import polars as pl
import pyarrow.parquet as pq

from systokardia.core.errors import DataError
from systokardia.core.hashing import config_hash, file_hash
from systokardia.core.names import check_period
from systokardia.data.bars import (
    BAR_SCHEMA,
    BARS_VERSION,
    BarBuilder,
    BarConfig,
    BarReport,
    empty_bars,
    resolve_sign_rule,
)
from systokardia.data.home import DataHome
from systokardia.data.store import store_dataset
from systokardia.ledger import DatasetRecord, Ledger
from systokardia.ledger.datasets import SYNTHETIC_PREFIX

#: Trade columns the builders read.
TRADE_COLUMNS = ("agg_id", "price", "qty", "time_us", "is_buyer_maker")
DEFAULT_BATCH_ROWS = 1_000_000


@dataclass(frozen=True)
class SourceMonth:
    """One cached month of trades, checked against its dataset record."""

    period: str
    record: DatasetRecord
    path: Path


@dataclass(frozen=True)
class BarBuild:
    """The result of :func:`build_bar_dataset`."""

    name: str
    identity: str
    config: BarConfig
    report: BarReport
    records: tuple[DatasetRecord, ...]
    created: bool


def month_range(start: str, end: str) -> list[str]:
    """Every ``yyyy-mm`` month from ``start`` to ``end``, both included.

    Raises:
        DataError: if a month is malformed or ``end`` is before ``start``.
    """
    first, last = check_period(start), check_period(end)
    if last < first:
        raise DataError(f"range ends before it starts: {start} to {end}")
    year, month = int(first[:4]), int(first[5:])
    months: list[str] = []
    while (current := f"{year:04d}-{month:02d}") <= last:
        months.append(current)
        year, month = (year + 1, 1) if month == 12 else (year, month + 1)
    return months


def _latest(records: Sequence[DatasetRecord], key: tuple[str, str, str, str]) -> DatasetRecord:
    found = [r for r in records if (r.provider, r.symbol, r.dataset, r.period) == key]
    if not found:
        raise DataError(f"no dataset record for {'/'.join(key[:3])} {key[3]}; fetch it first")
    return found[-1]


def source_months(
    home: DataHome,
    ledger: Ledger,
    provider: str,
    symbol: str,
    dataset: str,
    months: Sequence[str],
) -> list[SourceMonth]:
    """The cached months of a trade dataset, each checked against its latest record.

    Raises:
        DataError: if a month has no record, its file is missing, or the file does not match
            the file hash in its record.
    """
    records = ledger.list_datasets()
    found: list[SourceMonth] = []
    for period in months:
        record = _latest(records, (provider, symbol, dataset, period))
        path = home.parquet_path(provider, symbol, dataset, period)
        if not path.is_file():
            raise DataError(f"{path} is missing; fetch {provider}/{symbol}/{dataset} {period}")
        if file_hash(path) != record.file_hash:
            raise DataError(f"{path} does not match record {record.dataset_id}; it was changed")
        found.append(SourceMonth(period, record, path))
    return found


def buyer_maker_has_nulls(sources: Sequence[SourceMonth]) -> bool:
    """Whether ``is_buyer_maker`` is missing or has an empty value in any source month."""
    for source in sources:
        names = pq.read_schema(source.path).names
        if "is_buyer_maker" not in names:
            return True
        nulls = pl.scan_parquet(source.path).select(pl.col("is_buyer_maker").null_count())
        if nulls.collect().item():
            return True
    return False


def read_trades(
    sources: Sequence[SourceMonth], batch_rows: int = DEFAULT_BATCH_ROWS
) -> Iterator[pl.DataFrame]:
    """Trades of the source months in order, ``batch_rows`` at a time at most."""
    if batch_rows < 1:
        raise DataError(f"batch rows must be at least 1, got {batch_rows}")
    for source in sources:
        handle = pq.ParquetFile(source.path)
        columns = [c for c in TRADE_COLUMNS if c in handle.schema_arrow.names]
        for batch in handle.iter_batches(batch_size=batch_rows, columns=columns):
            frame = pl.from_arrow(batch)
            if not isinstance(frame, pl.DataFrame):
                raise DataError(f"{source.path} did not read as a table")
            yield frame


def bars_identity(config: BarConfig, sources: Sequence[SourceMonth], start: str, end: str) -> str:
    """SHA-256 of the config, the ordered source months and their content hashes, and the range."""
    return config_hash(
        {
            "bars_version": BARS_VERSION,
            "config": config.model_dump(mode="json"),
            "sources": [
                {"period": s.period, "content_hash": s.record.content_hash} for s in sources
            ],
            "range": {"from": start, "to": end},
        }
    )


def bars_dataset_name(config: BarConfig, identity: str, *, synthetic: bool = False) -> str:
    """``bars-<kind>-<first 8 hex of the identity>``, prefixed ``synthetic-`` for synthetic data."""
    name = f"bars-{config.kind.replace('_', '-')}-{identity[:8]}"
    return f"{SYNTHETIC_PREFIX}{name}" if synthetic else name


def _close_months(bars: pl.DataFrame) -> pl.Series:
    return pl.from_epoch(bars["close_us"], time_unit="us").dt.strftime("%Y-%m")


def build_bar_dataset(
    home: DataHome,
    ledger: Ledger,
    *,
    provider: str,
    symbol: str,
    dataset: str,
    start: str,
    end: str,
    config: BarConfig,
    batch_rows: int = DEFAULT_BATCH_ROWS,
    compression: str = "zstd",
    now: datetime | None = None,
) -> BarBuild:
    """Build bars over the months ``start`` to ``end`` of a cached trade dataset and store them.

    A sign rule ``auto`` is resolved over the whole range first. When every month of the same
    bar dataset is already stored, nothing is built and the stored records are returned.

    Raises:
        DataError: for a missing or changed source month, a partly stored bar dataset, trades
            that the builder refuses, or a bar that closes outside the range.
    """
    months = month_range(start, end)
    sources = source_months(home, ledger, provider, symbol, dataset, months)
    config = resolve_sign_rule(config, buyer_maker_has_nulls=buyer_maker_has_nulls(sources))
    identity = bars_identity(config, sources, start, end)
    synthetic = any(s.record.synthetic for s in sources)
    name = bars_dataset_name(config, identity, synthetic=synthetic)
    existing = [home.parquet_path(provider, symbol, name, m).exists() for m in months]
    if all(existing):
        records = ledger.list_datasets()
        stored = tuple(_latest(records, (provider, symbol, name, m)) for m in months)
        report = BarReport.model_validate(stored[0].provenance["bars"]["report"])
        return BarBuild(name, identity, config, report, stored, created=False)
    if any(existing):
        raise DataError(
            f"{provider}/{symbol}/{name} is partly stored; cached files are never replaced"
        )
    builder = BarBuilder(config)
    frames = [builder.feed(batch) for batch in read_trades(sources, batch_rows)]
    report = builder.finish()
    bars = pl.concat(frames) if frames else empty_bars()
    close_months = _close_months(bars)
    outside = sorted(set(close_months.to_list()) - set(months))
    if outside:
        raise DataError(f"bars close outside the range {start} to {end}: {', '.join(outside)}")
    provenance: dict[str, Any] = {
        "bars": {
            "version": BARS_VERSION,
            "identity": identity,
            "config": config.model_dump(mode="json"),
            "config_hash": config.digest(),
            "range": {"from": start, "to": end},
            "split": "utc month of close_us",
            "sources": [
                {
                    "dataset": f"{provider}/{symbol}/{dataset}",
                    "period": s.period,
                    "content_hash": s.record.content_hash,
                    "record": s.record.dataset_id,
                }
                for s in sources
            ],
            "report": report.model_dump(mode="json"),
        }
    }
    source_hashes = {
        f"{provider}/{symbol}/{dataset}/{s.period}": s.record.content_hash for s in sources
    }
    home.ensure()
    stored_records = [
        store_dataset(
            home,
            ledger,
            bars.filter(close_months == period),
            schema=BAR_SCHEMA,
            provider=provider,
            symbol=symbol,
            dataset=name,
            period=period,
            source_hashes=source_hashes,
            provenance=provenance,
            compression=compression,
            now=now,
            synthetic=synthetic,
        )
        for period in months
    ]
    return BarBuild(name, identity, config, report, tuple(stored_records), created=True)
