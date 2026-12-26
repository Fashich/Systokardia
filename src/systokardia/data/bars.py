"""Time, volume, dollar and tick imbalance bars from a stream of trades (PRD FR-D3, ADR 0005).

Bars are built from trades in chunks. The builder keeps its state between chunks, so the
output is the same for any chunking of the same trades, down to the last bit. Sums are taken
trade by trade in source order for that reason.

Definitions, shared by every bar kind:

- A trade belongs to exactly one bar. A trade is never split. ``start_us`` and ``close_us``
  are the times of the first and the last trade of the bar.
- Volume and dollar bars close on the first trade at which the running volume (or the running
  sum of price times quantity) reaches the threshold.
- Time bars group trades by UTC clock bucket ``[k * seconds, (k + 1) * seconds)``. A bucket
  with no trades gets no bar and is reported as a gap. The last bucket may still be open when
  the data ends, so it is always the partial bar.
- Tick imbalance bars close on the first trade at which ``|theta| >= E[T] * |E[b]|``, where
  ``theta`` is the sum of the trade signs in the bar. ``E[T]`` is clamped to the configured
  bounds and ``|E[b]|`` has a floor. The threshold is fixed while a bar is open. When a bar
  closes, ``E[T]`` moves towards its length and ``E[b]`` towards ``theta`` divided by its
  length, with an EWMA of weight ``2 / (span + 1)``.
- Trade signs come from ``is_buyer_maker`` (a buyer that is the maker means the seller was
  the aggressor: sign -1, otherwise +1) or from the tick rule (sign of the price change, the
  previous sign when the price does not change, 0 before the first change).
- ``max_pause_us`` is the longest pause between two consecutive trades that ends in the bar: the
  pauses inside the bar and the one from the last trade of the bar before it to its first trade.
  Every pause belongs to exactly one bar. The first bar has no trade before it, so only the
  pauses inside it count.
- Thresholds are configuration. They are never derived from the trades being built.
  :func:`suggest_threshold` works only on a calibration segment passed in by the caller.
- What is left at the end is reported as the partial bar and never emitted as a bar.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from datetime import date, datetime, timedelta
from typing import Annotated, Any, Literal, Self

import numpy as np
import numpy.typing as npt
import polars as pl
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator

from systokardia.core.config import Config
from systokardia.core.errors import DataError
from systokardia.data.normalize import ColumnSpec, TableSchema

#: Version of the bar definitions above. Part of every bar config, so it enters the hash.
#: Version 2 added ``max_pause_us``.
BARS_VERSION: Literal[2] = 2
SECOND_US = 1_000_000
DAY_SECONDS = 86_400
#: Gaps listed one by one in a report; the counts always cover all of them.
MAX_LISTED_GAPS = 1_000
_FIRST_WINDOW = 64
_EPOCH = datetime(1970, 1, 1)

BAR_SCHEMA = TableSchema(
    name="bars",
    columns=(
        ColumnSpec(name="bar_index", kind="int64"),
        ColumnSpec(name="start_us", kind="timestamp_us"),
        ColumnSpec(name="close_us", kind="timestamp_us"),
        ColumnSpec(name="open", kind="float64"),
        ColumnSpec(name="high", kind="float64"),
        ColumnSpec(name="low", kind="float64"),
        ColumnSpec(name="close", kind="float64"),
        ColumnSpec(name="volume", kind="float64"),
        ColumnSpec(name="dollar_volume", kind="float64"),
        ColumnSpec(name="trade_count", kind="int64"),
        ColumnSpec(name="first_agg_id", kind="int64"),
        ColumnSpec(name="last_agg_id", kind="int64"),
        ColumnSpec(name="max_pause_us", kind="int64"),
    ),
    sort_key=("bar_index",),
    id_column="bar_index",
    time_column="close_us",
)
_DTYPES = {
    spec.name: (pl.Float64 if spec.kind == "float64" else pl.Int64) for spec in BAR_SCHEMA.columns
}

PositiveFinite = Annotated[float, Field(gt=0, allow_inf_nan=False)]
Fraction = Annotated[float, Field(gt=0, le=1, allow_inf_nan=False)]
SignRule = Literal["buyer_maker", "tick_rule"]


class _BarConfig(Config):
    version: Literal[2] = BARS_VERSION


class TimeBarConfig(_BarConfig):
    """Bars of a fixed UTC clock length. ``seconds`` must divide a day."""

    kind: Literal["time"] = "time"
    seconds: int = Field(gt=0, le=DAY_SECONDS)

    @model_validator(mode="after")
    def _divides_a_day(self) -> Self:
        if DAY_SECONDS % self.seconds:
            raise ValueError(f"seconds must divide {DAY_SECONDS}, got {self.seconds}")
        return self


class VolumeBarConfig(_BarConfig):
    """Bars that close when the summed quantity reaches ``threshold``."""

    kind: Literal["volume"] = "volume"
    threshold: PositiveFinite


class DollarBarConfig(_BarConfig):
    """Bars that close when the summed price times quantity reaches ``threshold``."""

    kind: Literal["dollar"] = "dollar"
    threshold: PositiveFinite


class TickImbalanceBarConfig(_BarConfig):
    """Tick imbalance bars. ``sign_rule`` ``auto`` must be resolved before building."""

    kind: Literal["tick_imbalance"] = "tick_imbalance"
    initial_expected_ticks: PositiveFinite
    initial_expected_imbalance: Fraction
    ewma_span: int = Field(ge=1)
    min_expected_ticks: PositiveFinite
    max_expected_ticks: PositiveFinite
    min_abs_imbalance: Fraction
    sign_rule: Literal["auto", "buyer_maker", "tick_rule"] = "auto"

    @model_validator(mode="after")
    def _bounds(self) -> Self:
        if self.min_expected_ticks > self.max_expected_ticks:
            raise ValueError("min_expected_ticks must not be above max_expected_ticks")
        return self


BarConfig = Annotated[
    TimeBarConfig | VolumeBarConfig | DollarBarConfig | TickImbalanceBarConfig,
    Field(discriminator="kind"),
]
_CONFIG_ADAPTER: TypeAdapter[BarConfig] = TypeAdapter(BarConfig)


def parse_bar_config(data: Mapping[str, Any]) -> BarConfig:
    """Build a bar config from plain data, such as a JSON file.

    Raises:
        pydantic.ValidationError: if the data is not a valid bar config.
    """
    return _CONFIG_ADAPTER.validate_python(dict(data))


def resolve_sign_rule(config: BarConfig, *, buyer_maker_has_nulls: bool) -> BarConfig:
    """Replace sign rule ``auto`` by the rule the data allows; other configs are returned as is.

    ``auto`` means ``buyer_maker`` unless ``is_buyer_maker`` has an empty value anywhere in the
    data, then ``tick_rule``. The caller decides this over the whole input before building, so
    the rule never depends on how the trades are chunked. The resolved config is the one that
    is hashed and recorded.
    """
    if not isinstance(config, TickImbalanceBarConfig) or config.sign_rule != "auto":
        return config
    rule: SignRule = "tick_rule" if buyer_maker_has_nulls else "buyer_maker"
    return config.model_copy(update={"sign_rule": rule})


class Gap(BaseModel):
    """Empty time buckets ``[start_us, end_us)`` between two buckets that had trades."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    start_us: int
    end_us: int
    empty_buckets: int


class PartialBar(BaseModel):
    """Trades left at the end of the input that did not complete a bar."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    start_us: int
    last_us: int
    trade_count: int
    volume: float
    dollar_volume: float
    first_agg_id: int
    last_agg_id: int


class BarReport(BaseModel):
    """What a build produced and what it left out."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: str
    config_hash: str
    sign_rule: SignRule | None
    trades: int
    bars: int
    partial: PartialBar | None
    gap_count: int
    empty_buckets: int
    gaps: tuple[Gap, ...]
    gaps_truncated: bool


def _chain(start: float, values: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Running sums of ``values`` continuing from ``start``, one addition at a time."""
    return np.cumsum(np.concatenate(([start], values)))[1:]


class BarBuilder:
    """Builds bars from trade chunks fed in source order. Call :meth:`finish` at the end."""

    def __init__(self, config: BarConfig) -> None:
        if isinstance(config, TickImbalanceBarConfig) and config.sign_rule == "auto":
            raise DataError("sign rule 'auto' must be resolved first, see resolve_sign_rule")
        self.config = config
        self._finished = False
        self._trades = 0
        self._bars = 0
        self._last_time: int | None = None
        self._last_id: int | None = None
        # The open bar.
        self._count = 0
        self._start = self._close_us = self._first_id = self._last_agg = 0
        self._open = self._high = self._low = self._close = 0.0
        self._volume = self._dollar = 0.0
        self._theta = 0
        self._pause = 0
        # Time bars.
        self._width = config.seconds * SECOND_US if isinstance(config, TimeBarConfig) else 0
        self._bucket = 0
        self._gap_count = self._empty = 0
        self._gaps: list[Gap] = []
        # Tick imbalance bars.
        self._expected_ticks = self._expected_imbalance = 0.0
        if isinstance(config, TickImbalanceBarConfig):
            self._expected_ticks = config.initial_expected_ticks
            self._expected_imbalance = config.initial_expected_imbalance
        self._last_price: float | None = None
        self._last_sign = 0

    @property
    def sign_rule(self) -> SignRule | None:
        """The trade sign rule in use, or None for bars that do not use signs."""
        if isinstance(self.config, TickImbalanceBarConfig) and self.config.sign_rule != "auto":
            return self.config.sign_rule
        return None

    # ------------------------------------------------------------ input

    def _columns(
        self, frame: pl.DataFrame
    ) -> tuple[
        npt.NDArray[np.int64],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.int64],
    ]:
        missing = [c for c in ("agg_id", "price", "qty", "time_us") if c not in frame.columns]
        if missing:
            raise DataError(f"trades lack columns: {', '.join(missing)}")
        try:
            times = frame["time_us"].cast(pl.Int64, strict=True).to_numpy()
            prices = frame["price"].cast(pl.Float64, strict=True).to_numpy()
            qtys = frame["qty"].cast(pl.Float64, strict=True).to_numpy()
            ids = frame["agg_id"].cast(pl.Int64, strict=True).to_numpy()
        except pl.exceptions.PolarsError as exc:
            raise DataError(f"trades cannot be read as numbers: {exc}") from exc
        for name, values in (("price", prices), ("qty", qtys)):
            if np.isnan(values).any() or not (np.isfinite(values) & (values > 0)).all():
                raise DataError(f"every {name} must be a finite number above 0")
        if (np.diff(times) < 0).any() or (
            self._last_time is not None and times[0] < self._last_time
        ):
            raise DataError("trades must be in non-decreasing time_us order")
        if (np.diff(ids) <= 0).any() or (self._last_id is not None and ids[0] <= self._last_id):
            raise DataError("agg_id must increase from trade to trade")
        return times, prices, qtys, ids

    def _signs(self, frame: pl.DataFrame, prices: npt.NDArray[np.float64]) -> npt.NDArray[np.int64]:
        if self.sign_rule == "buyer_maker":
            if "is_buyer_maker" not in frame.columns:
                raise DataError("sign rule buyer_maker needs the is_buyer_maker column")
            makers = frame["is_buyer_maker"]
            if makers.null_count():
                raise DataError("is_buyer_maker has empty values; use sign rule tick_rule or auto")
            return np.where(makers.to_numpy().astype(bool), -1, 1).astype(np.int64)
        previous = prices[0] if self._last_price is None else self._last_price
        changes = np.sign(np.diff(np.concatenate(([previous], prices)))).astype(np.int64)
        index = np.where(changes != 0, np.arange(prices.size), -1)
        index = np.maximum.accumulate(index)
        signs = np.where(index >= 0, changes[np.maximum(index, 0)], self._last_sign)
        self._last_price = float(prices[-1])
        self._last_sign = int(signs[-1])
        return signs.astype(np.int64)

    # ------------------------------------------------------------ building

    def feed(self, trades: pl.DataFrame) -> pl.DataFrame:
        """Add the next chunk of trades and return the bars it closed, in :data:`BAR_SCHEMA`.

        Raises:
            DataError: for missing columns, prices or quantities that are not finite and
                positive, trades out of time or id order (also across chunks), empty
                ``is_buyer_maker`` under sign rule ``buyer_maker``, or a finished builder.
        """
        if self._finished:
            raise DataError("this bar builder is finished")
        rows: list[tuple[Any, ...]] = []
        if trades.height == 0:
            return _frame(rows)
        times, prices, qtys, ids = self._columns(trades)
        signs = self._signs(trades, prices) if self.sign_rule else None
        dollars = prices * qtys
        before = times[0] if self._last_time is None else self._last_time
        pauses = np.diff(times, prepend=before)
        buckets = times // self._width if self._width else None
        n = times.size
        pos = 0
        while pos < n:
            if buckets is not None:
                bucket = int(buckets[pos])
                if self._count and bucket != self._bucket:
                    rows.append(self._emit())
                    self._note_gap(bucket)
                self._bucket = bucket
                stop = int(np.searchsorted(buckets, bucket, side="right"))
                self._absorb(pos, stop, times, pauses, prices, qtys, dollars, ids, signs)
            else:
                hit = self._first_close(pos, qtys, dollars, signs)
                stop = n if hit < 0 else hit + 1
                self._absorb(pos, stop, times, pauses, prices, qtys, dollars, ids, signs)
                if hit >= 0:
                    length, theta = self._count, self._theta
                    rows.append(self._emit())
                    self._update_expectations(length, theta)
            pos = stop
        self._trades += n
        self._last_time, self._last_id = int(times[-1]), int(ids[-1])
        return _frame(rows)

    def _threshold(self) -> float:
        config = self.config
        if isinstance(config, VolumeBarConfig | DollarBarConfig):
            return config.threshold
        if not isinstance(config, TickImbalanceBarConfig):
            raise DataError(f"{config.kind} bars have no threshold")
        ticks = min(max(self._expected_ticks, config.min_expected_ticks), config.max_expected_ticks)
        return ticks * max(abs(self._expected_imbalance), config.min_abs_imbalance)

    def _first_close(
        self,
        pos: int,
        qtys: npt.NDArray[np.float64],
        dollars: npt.NDArray[np.float64],
        signs: npt.NDArray[np.int64] | None,
    ) -> int:
        """Index of the trade that closes the open bar, or -1 if the chunk ends first."""
        threshold = self._threshold()
        n = qtys.size
        start, width = pos, _FIRST_WINDOW
        volume, dollar, theta = self._volume, self._dollar, self._theta
        while start < n:
            stop = min(n, start + width)
            if isinstance(self.config, VolumeBarConfig):
                running = _chain(volume, qtys[start:stop])
                reached = running >= threshold
                volume = float(running[-1])
            elif isinstance(self.config, DollarBarConfig):
                running = _chain(dollar, dollars[start:stop])
                reached = running >= threshold
                dollar = float(running[-1])
            else:
                if signs is None:
                    raise DataError("tick imbalance bars need trade signs")
                sums = theta + np.cumsum(signs[start:stop])
                reached = np.abs(sums) >= threshold
                theta = int(sums[-1])
            found = np.flatnonzero(reached)
            if found.size:
                return start + int(found[0])
            start, width = stop, width * 2
        return -1

    def _absorb(
        self,
        pos: int,
        stop: int,
        times: npt.NDArray[np.int64],
        pauses: npt.NDArray[np.int64],
        prices: npt.NDArray[np.float64],
        qtys: npt.NDArray[np.float64],
        dollars: npt.NDArray[np.float64],
        ids: npt.NDArray[np.int64],
        signs: npt.NDArray[np.int64] | None,
    ) -> None:
        part = prices[pos:stop]
        if self._count == 0:
            self._start, self._first_id = int(times[pos]), int(ids[pos])
            self._open = self._high = self._low = float(part[0])
        self._high = max(self._high, float(part.max()))
        self._low = min(self._low, float(part.min()))
        self._close, self._close_us, self._last_agg = (
            float(part[-1]),
            int(times[stop - 1]),
            int(ids[stop - 1]),
        )
        self._count += stop - pos
        self._pause = max(self._pause, int(pauses[pos:stop].max()))
        self._volume = float(_chain(self._volume, qtys[pos:stop])[-1])
        self._dollar = float(_chain(self._dollar, dollars[pos:stop])[-1])
        if signs is not None:
            self._theta += int(signs[pos:stop].sum())

    def _emit(self) -> tuple[Any, ...]:
        row = (
            self._bars,
            self._start,
            self._close_us,
            self._open,
            self._high,
            self._low,
            self._close,
            self._volume,
            self._dollar,
            self._count,
            self._first_id,
            self._last_agg,
            self._pause,
        )
        self._bars += 1
        self._count, self._volume, self._dollar, self._theta, self._pause = 0, 0.0, 0.0, 0, 0
        return row

    def _note_gap(self, bucket: int) -> None:
        empty = bucket - self._bucket - 1
        if empty <= 0:
            return
        self._gap_count += 1
        self._empty += empty
        if len(self._gaps) < MAX_LISTED_GAPS:
            self._gaps.append(
                Gap(
                    start_us=(self._bucket + 1) * self._width,
                    end_us=bucket * self._width,
                    empty_buckets=empty,
                )
            )

    def _update_expectations(self, length: int, theta: int) -> None:
        if not isinstance(self.config, TickImbalanceBarConfig):
            return
        alpha = 2.0 / (self.config.ewma_span + 1)
        self._expected_ticks = alpha * length + (1 - alpha) * self._expected_ticks
        self._expected_imbalance = alpha * (theta / length) + (1 - alpha) * self._expected_imbalance

    def finish(self) -> BarReport:
        """End the input. The open bar, if any, is reported as partial and not emitted."""
        self._finished = True
        partial = None
        if self._count:
            partial = PartialBar(
                start_us=self._start,
                last_us=self._close_us,
                trade_count=self._count,
                volume=self._volume,
                dollar_volume=self._dollar,
                first_agg_id=self._first_id,
                last_agg_id=self._last_agg,
            )
        return BarReport(
            kind=self.config.kind,
            config_hash=self.config.digest(),
            sign_rule=self.sign_rule,
            trades=self._trades,
            bars=self._bars,
            partial=partial,
            gap_count=self._gap_count,
            empty_buckets=self._empty,
            gaps=tuple(self._gaps),
            gaps_truncated=self._gap_count > len(self._gaps),
        )


def _frame(rows: list[tuple[Any, ...]]) -> pl.DataFrame:
    return pl.DataFrame(rows, schema=_DTYPES, orient="row")


def empty_bars() -> pl.DataFrame:
    """A bar table with no rows, in :data:`BAR_SCHEMA`."""
    return _frame([])


def build_bars(
    batches: Iterable[pl.DataFrame], config: BarConfig
) -> tuple[pl.DataFrame, BarReport]:
    """Build every bar from ``batches`` and return them with the report.

    Raises:
        DataError: see :meth:`BarBuilder.feed`.
    """
    builder = BarBuilder(config)
    frames = [builder.feed(batch) for batch in batches]
    report = builder.finish()
    bars = pl.concat(frames) if frames else empty_bars()
    return bars, report


def suggest_threshold(
    calibration_segment: pl.DataFrame,
    target_bars_per_day: float,
    *,
    measure: Literal["dollar", "volume", "ticks"] = "dollar",
) -> float:
    """Suggest a bar threshold: the mean daily measure of the segment over the target.

    The day count is every UTC calendar day from the first to the last trade, days without
    trades included. Pass only a calibration segment that does not overlap the evaluation
    data (ADR 0005 decision 2). Never pass evaluation data: a threshold fitted on the data it
    is evaluated on is look-ahead.

    Raises:
        DataError: if the segment is empty or the target is not a positive finite number.
    """
    if not math.isfinite(target_bars_per_day) or target_bars_per_day <= 0:
        raise DataError(f"target bars per day must be above 0, got {target_bars_per_day}")
    if calibration_segment.height == 0:
        raise DataError("the calibration segment is empty")
    times = calibration_segment["time_us"]
    first, last = (_utc_date(int(v)) for v in (times.min(), times.max()))  # type: ignore[arg-type]
    days = (last - first).days + 1
    if measure == "dollar":
        total = float((calibration_segment["price"] * calibration_segment["qty"]).sum())
    elif measure == "volume":
        total = float(calibration_segment["qty"].sum())
    else:
        total = float(calibration_segment.height)
    return total / days / target_bars_per_day


def _utc_date(time_us: int) -> date:
    return (_EPOCH + timedelta(microseconds=time_us)).date()
