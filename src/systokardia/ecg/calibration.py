"""Dollar bar threshold from a calibration range (ADR 0005 decision 2).

The threshold is the mean daily dollar volume of the calibration range divided by the target
number of bars per day. Days are UTC calendar days and only whole ones count: trading has a daily
rhythm, so half a day would misstate the daily mean. Trades in a partial day at either edge of
the range are left out and counted. A whole day without trades counts as a day of zero volume.

The range is stated by the caller, not read off the first and last trade, so an empty day at an
edge is not lost. The function is pure: it sees only the trades it is given and refuses trades
outside the range. When the evaluation range is given, the calibration range must end before it
starts; calibrating on later data would be look-ahead.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Annotated, Literal, Self

import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict, Field, model_validator

from systokardia.core.config import Config
from systokardia.core.errors import DataError
from systokardia.data.bars import DollarBarConfig
from systokardia.ecg.intervals import checked_sources

CALIBRATION_VERSION: Literal[1] = 1
DAY_US = 86_400_000_000


class UtcRange(Config):
    """The half-open time range ``[start_us, end_us)`` in microseconds UTC."""

    start_us: int
    end_us: int

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.end_us <= self.start_us:
            raise ValueError("end_us must be after start_us")
        return self


class CalibrationConfig(Config):
    """The target and the calibration range. Both are registered, so neither has a default."""

    version: Literal[1] = CALIBRATION_VERSION
    target_bars_per_day: Annotated[float, Field(gt=0, allow_inf_nan=False)]
    calibration: UtcRange


class DollarCalibration(BaseModel):
    """A threshold with its provenance. ``used`` is the range of whole UTC days."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    threshold: Annotated[float, Field(gt=0, allow_inf_nan=False)]
    config: CalibrationConfig
    used: UtcRange
    days: int
    dollar_volume: float
    trades_used: int
    trades_left_out: int
    source_hashes: dict[str, str]

    def bar_config(self) -> DollarBarConfig:
        """The dollar bar config with this threshold."""
        return DollarBarConfig(threshold=self.threshold)


def calibrate_dollar_threshold(
    trades: pl.DataFrame,
    config: CalibrationConfig,
    source_hashes: Mapping[str, str],
    *,
    evaluation: UtcRange | None = None,
) -> DollarCalibration:
    """Compute the dollar threshold from the trades of the calibration range.

    The volume is summed exactly (``math.fsum``), so the threshold does not depend on the order
    or chunking of the trades.

    Raises:
        DataError: if the calibration range overlaps or follows ``evaluation``, holds no whole
            UTC day or no dollar volume, or if trades lie outside it or are unusable.
    """
    span = config.calibration
    if evaluation is not None and span.end_us > evaluation.start_us:
        if span.start_us < evaluation.end_us:
            raise DataError("the calibration and evaluation ranges overlap")
        raise DataError("calibrating on data after the evaluation range is look-ahead")
    sources = checked_sources(source_hashes)
    missing = [name for name in ("time_us", "price", "qty") if name not in trades.columns]
    if missing:
        raise DataError(f"trades lack columns: {', '.join(missing)}")
    first_day = -(-span.start_us // DAY_US)
    last_day = span.end_us // DAY_US
    if last_day <= first_day:
        raise DataError("the calibration range holds no whole UTC day")
    if trades.select("time_us", "price", "qty").null_count().sum_horizontal().item():
        raise DataError("trades have empty time_us, price or qty values")
    times = trades["time_us"].cast(pl.Int64).to_numpy()
    if ((times < span.start_us) | (times >= span.end_us)).any():
        raise DataError("trades lie outside the calibration range; pass only calibration data")
    dollars = (trades["price"].cast(pl.Float64) * trades["qty"].cast(pl.Float64)).to_numpy()
    if not (np.isfinite(dollars) & (dollars > 0)).all():
        raise DataError("every price times quantity must be a finite number above 0")
    inside = (times >= first_day * DAY_US) & (times < last_day * DAY_US)
    total = math.fsum(dollars[inside].tolist())
    if total <= 0:
        raise DataError("the whole days of the calibration range hold no dollar volume")
    days = last_day - first_day
    return DollarCalibration(
        threshold=total / days / config.target_bars_per_day,
        config=config,
        used=UtcRange(start_us=first_day * DAY_US, end_us=last_day * DAY_US),
        days=days,
        dollar_volume=total,
        trades_used=int(inside.sum()),
        trades_left_out=int((~inside).sum()),
        source_hashes=sources,
    )
