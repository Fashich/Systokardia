"""The interval series every Market ECG metric and detector works on (FR-E1, ADR 0005).

A beat is a bar and its interval is the close time of the bar minus the close time of the bar
before it, in seconds, from trade timestamps. The first bar has no interval, and the bar left
open at the end of the data is never part of a bar table. Entry ``k`` of every array of an
:class:`IntervalSeries` describes the interval that ends at ``close_us[k]``.

Three things can happen to an interval:

- **Valid.** It has a value: its natural log in the ``log`` variant (primary), or its seconds in
  the ``raw_seconds`` variant.
- **Zero.** Both bars closed at the same instant. It is a real observation: it stays in
  ``interval_s``, is flagged and counted, and never ends a segment. Its log does not exist, so in
  the ``log`` variant it is a missing beat that keeps its position. In the ``raw_seconds`` variant
  0 is an ordinary value.
- **Gap.** Trading stopped inside it: the longest pause between two consecutive trades, the one
  from the last trade before the interval to the first trade in it included, is above
  ``max_pause_s``. It is flagged, never imputed and never used. It belongs to no segment and ends
  the current one; the next segment starts with the next interval, the first one measured
  entirely after the gap. A long interval without a long pause is a slow bar, not a gap, and is
  valid (ADR 0005 decision 4 as changed on 2026-12-26).

A missing value is NaN in :attr:`IntervalSeries.values`, exactly where
:attr:`IntervalSeries.valid` is false. Nothing in this module reads data by itself: the caller
passes the bars, so reading an evaluation segment stays behind the ledger guard (ADR 0006).
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Annotated, Literal

import numpy as np
import numpy.typing as npt
import polars as pl
from pydantic import BaseModel, ConfigDict, Field, field_validator

from systokardia.core.config import Config
from systokardia.core.errors import DataError
from systokardia.core.hashing import config_hash, sha256_hex
from systokardia.data.bars import BarConfig, TickImbalanceBarConfig, TimeBarConfig

#: Version of the interval definition above. Part of every config, so it enters the hash.
INTERVALS_VERSION: Literal[1] = 1
REPORT_VERSION: Literal[1] = 1
#: ``segment_id`` of a gap, which belongs to no segment.
GAP_SEGMENT = -1
#: The bar kind ADR 0005 fixes as the primary beat.
PRIMARY_KIND = "dollar"

_SHA256 = re.compile(r"[0-9a-f]{64}")

BoolArray = npt.NDArray[np.bool_]
FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]


class IntervalConfig(Config):
    """How bars become an interval series. No registered parameter has a default.

    ``bars`` is the config the bars were built with, so the bar size is part of the hash.
    """

    version: Literal[1] = INTERVALS_VERSION
    variant: Literal["log", "raw_seconds"]
    max_pause_s: Annotated[float, Field(gt=0, allow_inf_nan=False)]
    bars: BarConfig

    @field_validator("bars")
    @classmethod
    def _carries_information(cls, bars: BarConfig) -> BarConfig:
        if isinstance(bars, TimeBarConfig):
            raise ValueError(
                "time bars have a constant duration, so their intervals carry no information "
                "(ADR 0005); use dollar, volume or tick imbalance bars"
            )
        if isinstance(bars, TickImbalanceBarConfig) and bars.sign_rule == "auto":
            raise ValueError("pass the bar config with its resolved sign rule, not 'auto'")
        return bars


class IntervalCounts(BaseModel):
    """What a series holds. Both shares are out of all intervals, gaps included."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    bars: int
    intervals: int
    gaps: int
    gap_share: float
    zero_intervals: int
    zero_share: float
    valid_beats: int
    segments: int
    longest_pause_s: float


class IntervalReport(BaseModel):
    """Summary of a series for reports and run records. Holds no per-bar value."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    version: Literal[1] = REPORT_VERSION
    config: IntervalConfig
    config_hash: str
    source_hashes: dict[str, str]
    content_hash: str
    synthetic: bool
    non_primary: bool
    first_close_us: int
    last_close_us: int
    counts: IntervalCounts


def checked_sources(source_hashes: Mapping[str, str]) -> dict[str, str]:
    """The source content hashes sorted by name.

    Raises:
        DataError: if there is none, or one is not a lowercase SHA-256 hex digest.
    """
    if not source_hashes:
        raise DataError("the content hashes of the source data are required")
    for name, digest in source_hashes.items():
        if not _SHA256.fullmatch(digest):
            raise DataError(f"source {name}: {digest!r} is not a lowercase SHA-256 hex digest")
    return dict(sorted(source_hashes.items()))


@dataclass(frozen=True, eq=False)
class IntervalSeries:
    """An immutable, validated interval series. Everything but the five inputs is derived.

    Args:
        bar_close_us: Close time of every bar, first bar included, in microseconds UTC.
        bar_max_pause_us: Longest pause between consecutive trades of every bar, in microseconds,
            as :mod:`systokardia.data.bars` defines it. The entry of the first bar is not used,
            because that bar has no interval.
        config: The interval config.
        source_hashes: Content hashes of the bar tables (or trades) by name.
        synthetic: Whether the bars come from synthetic data.

    Raises:
        DataError: for fewer than two bars, times that are not integers, close times that go back,
            pauses that do not fit their interval, or missing source hashes.
    """

    bar_close_us: npt.ArrayLike = field(repr=False)
    bar_max_pause_us: npt.ArrayLike = field(repr=False)
    config: IntervalConfig
    source_hashes: Mapping[str, str]
    synthetic: bool = field(kw_only=True)

    #: Close time of the bar that ends each interval; the time the interval is known.
    close_us: IntArray = field(init=False, repr=False)
    #: Measured length of every interval in seconds, zeros and gaps included.
    interval_s: FloatArray = field(init=False, repr=False)
    #: Natural log of ``interval_s``; NaN for a zero or a gap.
    log_interval: FloatArray = field(init=False, repr=False)
    #: Longest pause between consecutive trades in every interval, in seconds.
    longest_pause_s: FloatArray = field(init=False, repr=False)
    gap: BoolArray = field(init=False, repr=False)
    zero: BoolArray = field(init=False, repr=False)
    #: Segment number from 0, or :data:`GAP_SEGMENT`.
    segment_id: IntArray = field(init=False, repr=False)
    #: The series of the configured variant; NaN where ``valid`` is false.
    values: FloatArray = field(init=False, repr=False)
    valid: BoolArray = field(init=False, repr=False)
    counts: IntervalCounts = field(init=False)
    content_hash: str = field(init=False)

    def __post_init__(self) -> None:
        closes = _as_closes(self.bar_close_us)
        pauses = _as_pauses(self.bar_max_pause_us, closes)
        sources = checked_sources(self.source_hashes)
        interval_s = np.diff(closes) / 1e6
        longest_pause_s = pauses[1:] / 1e6
        gap = longest_pause_s > self.config.max_pause_s
        zero = interval_s == 0
        log_interval = np.full(interval_s.size, np.nan)
        np.log(interval_s, out=log_interval, where=~(gap | zero))
        # A segment starts at each usable interval that is the first one or follows a gap.
        starts = ~gap & np.concatenate(([True], gap[:-1]))
        segment_id = np.where(gap, GAP_SEGMENT, np.cumsum(starts) - 1).astype(np.int64)
        if self.config.variant == "log":
            valid, values = ~(gap | zero), log_interval
        else:
            valid, values = ~gap, np.where(gap, np.nan, interval_s)
        counts = IntervalCounts(
            bars=closes.size,
            intervals=interval_s.size,
            gaps=int(gap.sum()),
            gap_share=int(gap.sum()) / interval_s.size,
            zero_intervals=int(zero.sum()),
            zero_share=int(zero.sum()) / interval_s.size,
            valid_beats=int(valid.sum()),
            segments=int(starts.sum()),
            longest_pause_s=float(longest_pause_s.max()),
        )
        digest = config_hash(
            {
                "type": "interval_series",
                "config": self.config.model_dump(mode="json"),
                "source_hashes": sources,
                "synthetic": self.synthetic,
                "bar_close_us": sha256_hex(closes.astype("<i8").tobytes()),
                "max_pause_us": sha256_hex(pauses[1:].astype("<i8").tobytes()),
            }
        )
        derived = {
            "bar_close_us": closes,
            "bar_max_pause_us": pauses,
            "source_hashes": MappingProxyType(sources),
            "close_us": closes[1:],
            "interval_s": interval_s,
            "log_interval": log_interval,
            "longest_pause_s": longest_pause_s,
            "gap": gap,
            "zero": zero,
            "segment_id": segment_id,
            "values": values,
            "valid": valid,
            "counts": counts,
            "content_hash": digest,
        }
        for name, value in derived.items():
            if isinstance(value, np.ndarray):
                value.flags.writeable = False
            object.__setattr__(self, name, value)

    def __len__(self) -> int:
        return int(self.interval_s.size)

    @property
    def non_primary(self) -> bool:
        """True when the bars are not dollar bars, the primary beat of ADR 0005."""
        return self.config.bars.kind != PRIMARY_KIND

    def report(self) -> IntervalReport:
        """The config, hashes, flags and counts, without any per-bar value."""
        return IntervalReport(
            config=self.config,
            config_hash=self.config.digest(),
            source_hashes=dict(self.source_hashes),
            content_hash=self.content_hash,
            synthetic=self.synthetic,
            non_primary=self.non_primary,
            first_close_us=int(self.close_us[0]),
            last_close_us=int(self.close_us[-1]),
            counts=self.counts,
        )


def _as_micros(values: npt.ArrayLike, name: str) -> IntArray:
    array = np.asarray(values)
    if array.ndim != 1:
        raise DataError(f"{name} must be one-dimensional, got {array.ndim} dimensions")
    if array.size < 2:
        raise DataError(f"an interval needs at least two bars, got {array.size} {name}")
    if not np.issubdtype(array.dtype, np.integer):
        raise DataError(f"{name} must be integer microseconds, got {array.dtype}")
    return array.astype(np.int64, copy=True)


def _as_pauses(values: npt.ArrayLike, closes: IntArray) -> IntArray:
    """The pauses, checked against the intervals: a pause above 0 and no longer than each one."""
    pauses = _as_micros(values, "bar pauses")
    if pauses.size != closes.size:
        raise DataError(f"{closes.size} bar close times but {pauses.size} bar pauses")
    lengths, inside = np.diff(closes), pauses[1:]
    wrong = np.flatnonzero((inside > lengths) | (inside < np.minimum(lengths, 1)))
    if wrong.size:
        raise DataError(f"the longest pause of bar {int(wrong[0]) + 1} does not fit its interval")
    return pauses


def _as_closes(values: npt.ArrayLike) -> IntArray:
    closes = _as_micros(values, "bar close times")
    back = np.flatnonzero(np.diff(closes) < 0)
    if back.size:
        raise DataError(f"bar close times go back in time after bar {int(back[0])}")
    return closes


def build_interval_series(
    bars: pl.DataFrame,
    config: IntervalConfig,
    source_hashes: Mapping[str, str],
    *,
    synthetic: bool,
) -> IntervalSeries:
    """Build the series from a bar table in :data:`~systokardia.data.bars.BAR_SCHEMA`.

    Bar numbers must be consecutive: a bar missing from the middle of the table would merge two
    intervals into one that never happened. ``config.bars`` must be the config the table was
    built with; the table does not carry it, so this cannot be checked here.

    Raises:
        DataError: for missing or empty columns (bars built before bars version 2 have no
            ``max_pause_us`` and must be built again), bar numbers with a hole, or anything
            :class:`IntervalSeries` refuses.
    """
    for name in ("bar_index", "close_us", "max_pause_us"):
        if name not in bars.columns:
            raise DataError(f"the bar table lacks column {name}; build the bars again")
        if bars[name].null_count():
            raise DataError(f"bar column {name} has empty values")
    holes = np.flatnonzero(np.diff(bars["bar_index"].to_numpy()) != 1)
    if holes.size:
        after = bars["bar_index"][int(holes[0])]
        raise DataError(f"bar_index must be consecutive; the bar after {after} is missing")
    return IntervalSeries(
        bars["close_us"].to_numpy(),
        bars["max_pause_us"].to_numpy(),
        config,
        source_hashes,
        synthetic=synthetic,
    )
