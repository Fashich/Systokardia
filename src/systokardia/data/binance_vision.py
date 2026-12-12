"""Binance Vision monthly spot aggTrades provider (ADR 0004 decision 1, ADR 0007 section 4).

Files come from ``https://data.binance.vision/data/spot/monthly/aggTrades/<SYMBOL>/``, named
``<SYMBOL>-aggTrades-<yyyy-mm>.zip``, each with a ``.CHECKSUM`` file in ``sha256sum`` format
beside it. The archive holds one CSV with eight columns: aggregate trade id, price, quantity,
first trade id, last trade id, timestamp, was the buyer the maker, was the trade the best price
match.

What is not taken on trust, and why:

- **Timestamp unit.** The binance-public-data README says spot timestamps from 1 January 2025
  onwards are in microseconds; earlier files are in milliseconds. The unit is detected from the
  values of each file instead of from its month, and a file that mixes units is refused.
- **Header row.** The README does not say whether the CSV has a header. A first line whose first
  field is not an integer is taken as a header; both forms give the same table.

This module does no networking itself: downloads go through the :class:`Fetcher` it is given.
"""

from __future__ import annotations

import codecs
import contextlib
import io
import re
import stat
import zipfile
from collections.abc import Generator, Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import polars as pl

from systokardia.core.errors import DataError
from systokardia.core.names import check_name, check_period
from systokardia.data.home import DataHome
from systokardia.data.normalize import timestamps_to_us
from systokardia.data.provider import (
    TRADE_SCHEMA,
    DatasetMeta,
    Fetcher,
    ProviderTerms,
    SourceFile,
    Trade,
    trades_from_batches,
)
from systokardia.data.store import parse_checksum, verify_source

PROVIDER_NAME = "binance-vision"
DATASET = "aggtrades"
BASE_URL = "https://data.binance.vision/"
#: Binance Vision Dataset Terms as read on 2026-12-07 (see docs/DATA_SOURCES.md and ADR 0004).
TERMS = ProviderTerms(
    title="Binance Vision Dataset Terms",
    version="1.0",
    date="2026-08-26",
    document_sha256="0ec62cd26207f8be17f424d83240f671280ec4b17f7ef9a0026e7b6e0258121f",
    date_read="2026-12-07",
    license="CC BY-NC-SA 4.0",
    redistribution="never",
    publishable="aggregates",
)

TimeUnit = Literal["ms", "us"]
#: Raw CSV columns in file order, read as these types before conversion.
_RAW_COLUMNS: dict[str, type[pl.DataType]] = {
    "agg_id": pl.Int64,
    "price": pl.Float64,
    "qty": pl.Float64,
    "first_id": pl.Int64,
    "last_id": pl.Int64,
    "time": pl.Int64,
    "is_buyer_maker": pl.String,
    "is_best_match": pl.String,
}
#: Ranges that tell the units apart: either covers 1973 to 5138, and they do not overlap.
_UNIT_RANGES: dict[TimeUnit, tuple[int, int]] = {
    "ms": (10**11, 10**14),
    "us": (10**14, 10**17),
}
_SYMBOL = re.compile(r"^[A-Z0-9]{2,32}$")
_BOOLS = {"true": True, "false": False}
_BATCH_BYTES = 64 << 20


def _symbol(symbol: str) -> str:
    upper = check_name("symbol", symbol).upper()
    if not _SYMBOL.fullmatch(upper):
        raise DataError(f"symbol {symbol!r} must be 2 to 32 letters and digits, like BTCUSDT")
    return upper


def monthly_aggtrades_url(symbol: str, period: str) -> tuple[str, str]:
    """Return the file name and URL of one month of spot aggTrades for ``symbol``."""
    upper = _symbol(symbol)
    name = f"{upper}-aggTrades-{check_period(period)}.zip"
    return name, f"{BASE_URL}data/spot/monthly/aggTrades/{upper}/{name}"


def detect_time_unit(values: pl.Series) -> TimeUnit:
    """Tell whether integer epoch timestamps are in milliseconds or microseconds.

    Every non-null value must fall in the same unit's range.

    Raises:
        DataError: if there are no values, a value fits neither unit, or the units are mixed.
    """
    present = values.drop_nulls()
    if present.len() == 0:
        raise DataError("no timestamps to detect a unit from")
    found: set[TimeUnit] = set()
    for unit, (low, high) in _UNIT_RANGES.items():
        inside = int(((present >= low) & (present < high)).sum())
        if inside:
            found.add(unit)
        present = present.filter((present < low) | (present >= high))
    if present.len():
        raise DataError(
            f"cannot tell the timestamp unit of {present[0]}: it is neither epoch milliseconds "
            "nor epoch microseconds between 1973 and 5138"
        )
    if len(found) > 1:
        raise DataError("timestamps are mixed: some in milliseconds, some in microseconds")
    return found.pop()


class AggTradesZip:
    """One aggTrades zip archive, read lazily in batches of about ``batch_bytes`` of CSV.

    Opening reads the first batch to find the header row and the timestamp unit. Every later
    batch must have the same unit.
    """

    def __init__(self, path: Path, *, batch_bytes: int = _BATCH_BYTES) -> None:
        self.path = path
        self._batch_bytes = max(1, batch_bytes)
        try:
            with zipfile.ZipFile(path) as archive:
                members = [m for m in archive.namelist() if m.lower().endswith(".csv")]
        except (zipfile.BadZipFile, OSError) as exc:
            raise DataError(f"{path.name} is not a readable zip archive: {exc}") from exc
        if len(members) != 1:
            raise DataError(f"{path.name} must hold exactly one CSV file, found {len(members)}")
        self.member: str = members[0]
        self.header: tuple[str, ...] | None = None
        self.time_unit: TimeUnit = "ms"
        with contextlib.closing(self._raw_batches()) as raw:
            first = next(raw, None)
        if first is None:
            raise DataError(f"{path.name} contains no trades")
        self.time_unit = detect_time_unit(first["time"])

    def _raw_batches(self) -> Generator[pl.DataFrame]:
        with zipfile.ZipFile(self.path) as archive, archive.open(self.member) as stream:
            first_line = stream.readline()
            text = codecs.decode(first_line.removeprefix(codecs.BOM_UTF8), "utf-8").strip()
            fields = [field.strip() for field in text.split(",")] if text else []
            pending: list[bytes] = []
            if fields and not fields[0].lstrip("-").isdigit():
                if len(fields) != len(_RAW_COLUMNS):
                    raise DataError(
                        f"{self.member}: header has {len(fields)} fields, expected "
                        f"{len(_RAW_COLUMNS)} columns"
                    )
                self.header = tuple(fields)
            elif first_line.strip():
                pending.append(first_line.removeprefix(codecs.BOM_UTF8))
            while True:
                lines = stream.readlines(self._batch_bytes)
                chunk = pending + [line for line in lines if line.strip()]
                pending = []
                if chunk:
                    yield self._parse(b"".join(chunk))
                if not lines:
                    return

    def _parse(self, data: bytes) -> pl.DataFrame:
        fields = data.split(b"\n", 1)[0].count(b",") + 1
        if fields != len(_RAW_COLUMNS):
            raise DataError(
                f"{self.member}: rows have {fields} fields, expected {len(_RAW_COLUMNS)} columns"
            )
        try:
            frame = pl.read_csv(
                io.BytesIO(data),
                has_header=False,
                new_columns=list(_RAW_COLUMNS),
                schema_overrides=_RAW_COLUMNS,
            )
        except pl.exceptions.PolarsError as exc:
            raise DataError(f"{self.member}: cannot parse rows: {exc}") from exc
        return frame

    def batches(self) -> Iterator[pl.DataFrame]:
        """Trades in :data:`TRADE_SCHEMA`, one batch at a time, in file order.

        Raises:
            DataError: if a batch changes timestamp unit or holds values that cannot be read.
        """
        for raw in self._raw_batches():
            unit = detect_time_unit(raw["time"])
            if unit != self.time_unit:
                raise DataError(
                    f"{self.member} changes timestamp unit from {self.time_unit} to {unit}"
                )
            yield self._convert(raw)

    def trades(self) -> Iterator[Trade]:
        """Trades one at a time, in file order."""
        return trades_from_batches(self.batches())

    def _convert(self, raw: pl.DataFrame) -> pl.DataFrame:
        columns = {
            "agg_id": raw["agg_id"],
            "price": raw["price"],
            "qty": raw["qty"],
            "first_id": raw["first_id"],
            "last_id": raw["last_id"],
            "time_us": timestamps_to_us(raw["time"], self.time_unit),
            "is_buyer_maker": self._bool(raw["is_buyer_maker"]),
            "is_best_match": self._bool(raw["is_best_match"]),
        }
        for name, series in columns.items():
            nulls = series.null_count()
            if nulls and not TRADE_SCHEMA.column(name).nullable:
                raise DataError(f"{self.member}: {name} has {nulls} null values")
        return pl.DataFrame([series.alias(name) for name, series in columns.items()])

    def _bool(self, series: pl.Series) -> pl.Series:
        lowered = series.str.strip_chars().str.to_lowercase()
        unknown = lowered.filter(lowered.is_not_null() & ~lowered.is_in(list(_BOOLS)))
        if unknown.len():
            raise DataError(
                f"{self.member}: {series.name} has a value {unknown[0]!r}, not True/False"
            )
        return lowered.replace_strict(_BOOLS, default=None, return_dtype=pl.Boolean).alias(
            series.name
        )


class BinanceAggTrades:
    """One month of one symbol, cached and verified. Implements ``ProviderDataset``."""

    def __init__(self, meta: DatasetMeta, source: AggTradesZip) -> None:
        self._meta = meta
        self._source = source

    @property
    def meta(self) -> DatasetMeta:
        """Metadata, including the detected timestamp unit and header form."""
        return self._meta

    def batches(self) -> Iterator[pl.DataFrame]:
        """Trades in :data:`TRADE_SCHEMA`, one batch at a time."""
        return self._source.batches()

    def trades(self) -> Iterator[Trade]:
        """Trades one at a time."""
        return self._source.trades()


class BinanceVisionProvider:
    """Monthly spot aggTrades from Binance Vision. Implements ``MarketDataProvider``.

    A month is fetched once: the checksum file and the zip are kept in the raw cache of the data
    home, and a cached zip is checked against the cached checksum before it is used. The checksum
    file is cached only after the zip matched it. The access time is when the zip was fetched
    (UTC, to the second), so rebuilding a lost Parquet file later gives the same provenance.
    """

    name = PROVIDER_NAME
    dataset = DATASET
    terms = TERMS

    def __init__(
        self,
        home: DataHome,
        fetcher: Fetcher,
        *,
        batch_bytes: int = _BATCH_BYTES,
    ) -> None:
        self._home = home
        self._fetcher = fetcher
        self._batch_bytes = batch_bytes

    def open(self, symbol: str, period: str) -> BinanceAggTrades:
        """Fetch (once), verify and open one month of spot aggTrades.

        Raises:
            DataError: if a name is invalid, the month is not published, the checksum does not
                match, or the file cannot be read.
        """
        upper = _symbol(symbol)
        name, url = monthly_aggtrades_url(upper, period)
        target = self._home.raw_path(PROVIDER_NAME, upper, DATASET, name)
        checksum_path = target.with_name(f"{name}.CHECKSUM")
        if checksum_path.exists():
            text = checksum_path.read_text(encoding="utf-8")
        else:
            text = self._fetch_checksum(url, name)
        digest = parse_checksum(text, name)
        if target.exists():
            verify_source(target, digest)
        else:
            self._fetcher.download(url, target, digest)
        if not checksum_path.exists():
            # Kept only once the zip it describes is verified and in place.
            _write_read_only(checksum_path, text)
        source = AggTradesZip(target, batch_bytes=self._batch_bytes)
        meta = DatasetMeta(
            provider=PROVIDER_NAME,
            dataset=DATASET,
            symbol=upper,
            period=period,
            terms=TERMS,
            accessed_at=_downloaded_at(target),
            sources=(SourceFile(name=name, url=url, sha256=digest),),
            details={
                "csv_member": source.member,
                "header": source.header is not None,
                "time_unit": source.time_unit,
                "checksum_method": "SHA-256 against the .CHECKSUM file",
            },
        )
        return BinanceAggTrades(meta, source)

    def _fetch_checksum(self, url: str, name: str) -> str:
        data = self._fetcher.get_bytes(f"{url}.CHECKSUM")
        try:
            return data.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise DataError(f"{name}.CHECKSUM is not text") from exc


def _write_read_only(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="") as stream:
        stream.write(text)
    path.chmod(stat.S_IREAD | stat.S_IRGRP | stat.S_IROTH)


def _downloaded_at(path: Path) -> str:
    """When a cached file was fetched, UTC to the second, from its modification time.

    Cached files are read-only and never rewritten, so the time stays the fetch time.
    """
    return datetime.fromtimestamp(path.stat().st_mtime, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
