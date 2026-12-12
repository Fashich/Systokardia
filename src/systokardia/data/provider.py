"""The market data provider interface (ADR 0004, PRD FR-D1).

A provider opens one dataset for a symbol and a month. The dataset carries its metadata
(provider name, terms version and date, access date, source files and their SHA-256) and gives
its trades lazily, as batches in :data:`TRADE_SCHEMA` or as :class:`Trade` tuples.

This module has no network code. A provider that downloads gets a :class:`Fetcher` from the
caller, so core, validation and the rest of the data layer never import a network client, and
another provider can be added without changing anything here.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, NamedTuple, Protocol, runtime_checkable

import polars as pl
from pydantic import BaseModel, ConfigDict, Field, computed_field, field_validator

from systokardia.core.errors import DataError
from systokardia.core.names import NAME_PATTERN, PERIOD_PATTERN
from systokardia.data.home import DataHome
from systokardia.data.normalize import ColumnSpec, TableSchema
from systokardia.data.store import store_dataset
from systokardia.ledger import DatasetRecord, Ledger

_SHA256 = r"^[0-9a-f]{64}$"

#: Aggregated trades after normalization. Times are int64 microseconds since the epoch, UTC.
#: ``is_best_match`` is nullable for providers that do not report it.
TRADE_SCHEMA = TableSchema(
    name="aggtrades",
    columns=(
        ColumnSpec(name="agg_id", kind="int64"),
        ColumnSpec(name="price", kind="float64"),
        ColumnSpec(name="qty", kind="float64"),
        ColumnSpec(name="first_id", kind="int64"),
        ColumnSpec(name="last_id", kind="int64"),
        ColumnSpec(name="time_us", kind="timestamp_us"),
        ColumnSpec(name="is_buyer_maker", kind="bool"),
        ColumnSpec(name="is_best_match", kind="bool", nullable=True),
    ),
    sort_key=("agg_id",),
    id_column="agg_id",
    time_column="time_us",
)


class Trade(NamedTuple):
    """One aggregated trade, in :data:`TRADE_SCHEMA` column order."""

    agg_id: int
    price: float
    qty: float
    first_id: int
    last_id: int
    time_us: int
    is_buyer_maker: bool
    is_best_match: bool | None


#: What the public static export may show from a provider's data (ADR 0009 decision 5).
#: ``none``: nothing. ``aggregates``: figures and aggregate tables only, never series.
#: ``series_with_attribution``: unmodified series too, with the provider's attribution.
Publishable = Literal["none", "aggregates", "series_with_attribution"]


class ProviderTerms(BaseModel):
    """The terms of use a provider's data was taken under, as recorded in DATA_SOURCES.md.

    ``date`` and ``document_sha256`` are None when the terms page shows no date or no copy
    of it was hashed; they are never filled in by guess.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    title: str = Field(min_length=1)
    version: str = Field(min_length=1)
    date: str | None = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    document_sha256: str | None = Field(pattern=_SHA256)
    date_read: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    license: str = Field(min_length=1)
    redistribution: str = Field(min_length=1)
    publishable: Publishable


class SourceFile(BaseModel):
    """One file a dataset was read from, with the SHA-256 it was verified against."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(min_length=1)
    url: str = Field(min_length=1)
    sha256: str = Field(pattern=_SHA256)


class DatasetMeta(BaseModel):
    """What a provider states about one dataset. It goes into the ledger as provenance."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    provider: str = Field(pattern=NAME_PATTERN)
    dataset: str = Field(pattern=NAME_PATTERN)
    symbol: str = Field(pattern=NAME_PATTERN)
    period: str = Field(pattern=PERIOD_PATTERN)
    terms: ProviderTerms
    #: When the source was fetched, UTC, to the second: ``yyyy-mm-ddThh:mm:ssZ``.
    accessed_at: str
    sources: tuple[SourceFile, ...]
    details: dict[str, Any] = Field(default_factory=dict)

    @field_validator("accessed_at")
    @classmethod
    def _is_a_utc_time(cls, value: str) -> str:
        try:
            parsed = datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ")
        except ValueError as exc:
            raise ValueError(
                f"accessed_at {value!r} must be a UTC time, yyyy-mm-ddThh:mm:ssZ"
            ) from exc
        return parsed.strftime("%Y-%m-%dT%H:%M:%SZ")

    @computed_field  # type: ignore[prop-decorator]
    @property
    def access_date(self) -> str:
        """The UTC date of ``accessed_at``."""
        return self.accessed_at[:10]

    def source_hashes(self) -> dict[str, str]:
        """Source file names and their SHA-256, for the dataset record."""
        return {source.name: source.sha256 for source in self.sources}

    def provenance(self) -> dict[str, Any]:
        """Terms, access time and date, sources and reading details as plain JSON data.

        Provenance is part of the ledger record, not of the content hash, so the time a file
        was fetched never changes the dataset's identity.
        """
        return self.model_dump(
            mode="json",
            include={"terms", "accessed_at", "access_date", "sources", "details"},
        )


@runtime_checkable
class ProviderDataset(Protocol):
    """One opened dataset: its metadata and a lazy view of its trades."""

    @property
    def meta(self) -> DatasetMeta:
        """Metadata of the dataset."""
        ...

    def batches(self) -> Iterator[pl.DataFrame]:
        """Trades in :data:`TRADE_SCHEMA`, a batch at a time, in source order."""
        ...

    def trades(self) -> Iterator[Trade]:
        """Trades one at a time, in source order."""
        ...


@runtime_checkable
class TableDataset(Protocol):
    """One opened dataset that is a small table in its own schema, such as a daily series."""

    @property
    def meta(self) -> DatasetMeta:
        """Metadata of the dataset."""
        ...

    @property
    def schema(self) -> TableSchema:
        """Schema of :meth:`table`."""
        ...

    def table(self) -> pl.DataFrame:
        """The whole table, in source order."""
        ...


@runtime_checkable
class MarketDataProvider(Protocol):
    """A source of market data that can be swapped without touching the core."""

    @property
    def name(self) -> str:
        """Provider name, used in paths and in the ledger."""
        ...

    @property
    def dataset(self) -> str:
        """Dataset type the provider delivers, used in paths and in the ledger."""
        ...

    @property
    def terms(self) -> ProviderTerms:
        """The terms of use the data is taken under."""
        ...

    def open(self, symbol: str, period: str) -> ProviderDataset | TableDataset:
        """Make one month of one symbol available, fetching it if needed."""
        ...


class Fetcher(Protocol):
    """What a downloading provider needs from the network layer."""

    def get_bytes(self, url: str, *, max_bytes: int = ...) -> bytes:
        """Return a small file, such as a checksum file."""
        ...

    def download(self, url: str, target: Path, sha256: str) -> Path:
        """Download to ``target``, placing it only if it matches ``sha256``."""
        ...


def trades_from_batches(batches: Iterable[pl.DataFrame]) -> Iterator[Trade]:
    """Turn trade batches into :class:`Trade` tuples, reading one batch at a time."""
    for batch in batches:
        for row in batch.select(TRADE_SCHEMA.names).iter_rows():
            yield Trade(*row)


def store_provider_dataset(
    home: DataHome,
    ledger: Ledger,
    dataset: ProviderDataset,
    *,
    compression: str = "zstd",
    now: datetime | None = None,
) -> DatasetRecord:
    """Normalize a provider dataset, write it to the Parquet cache and record it.

    The record carries the source hashes and the provider metadata as provenance.

    Raises:
        DataError: if the dataset has no trades, or a name, the table or the write is refused.
    """
    batches = list(dataset.batches())
    if not batches or not any(batch.height for batch in batches):
        raise DataError(f"{dataset.meta.symbol} {dataset.meta.period} contains no trades")
    meta = dataset.meta
    return store_dataset(
        home,
        ledger,
        # Keep the batches as chunks instead of copying them into one block.
        pl.concat(batches, rechunk=False),
        schema=TRADE_SCHEMA,
        provider=meta.provider,
        symbol=meta.symbol,
        dataset=meta.dataset,
        period=meta.period,
        source_hashes=meta.source_hashes(),
        provenance=meta.provenance(),
        compression=compression,
        now=now,
    )


def store_table_dataset(
    home: DataHome,
    ledger: Ledger,
    dataset: TableDataset,
    *,
    compression: str = "zstd",
    now: datetime | None = None,
) -> DatasetRecord:
    """Normalize a table dataset, write it to the Parquet cache and record it.

    Raises:
        DataError: if the table is empty, or a name, the table or the write is refused.
    """
    meta = dataset.meta
    frame = dataset.table()
    if frame.height == 0:
        raise DataError(f"{meta.symbol} {meta.period} contains no rows")
    return store_dataset(
        home,
        ledger,
        frame,
        schema=dataset.schema,
        provider=meta.provider,
        symbol=meta.symbol,
        dataset=meta.dataset,
        period=meta.period,
        source_hashes=meta.source_hashes(),
        provenance=meta.provenance(),
        compression=compression,
        now=now,
    )
