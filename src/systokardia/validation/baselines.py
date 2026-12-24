"""Baseline variance forecasters with one interface (FR-V8).

A forecaster is a configuration. ``fit(data)`` estimates it on training data and returns a fitted
forecaster, or :class:`NotComputable` with the reason. ``one_step(data)`` on the fitted
forecaster returns ``n + 1`` variance forecasts, where entry ``t`` is the forecast for
observation ``t`` made from observations before ``t`` only. ``NaN`` marks times with too little
history.

Data are returns and the realized variance to forecast. Without intraday data the realized
variance is the squared return, an unbiased but very noisy proxy when the mean return is small.

- ``rolling``: mean of the last ``window`` realized variances.
- ``last-value``: the previous realized variance.
- ``historical-mean``: mean of all earlier realized variances.
- ``garch`` and ``gjr-garch``: :mod:`systokardia.validation.garch`, from the returns.

Forecasts are for one step ahead. Longer horizons are not implemented; aggregate the data to the
wanted horizon first.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Annotated, Literal, Protocol

import numpy as np
import numpy.typing as npt
from pydantic import Field

from systokardia.core.config import Config
from systokardia.core.errors import ConfigError, DataError
from systokardia.validation.garch import FloatArray, GarchConfig, GarchFit, fit_garch
from systokardia.validation.labels import IntArray
from systokardia.validation.results import NotComputable
from systokardia.validation.splits import Split


@dataclass(frozen=True, eq=False)
class VarianceData:
    """Returns and the realized variance of the same observations, in time order."""

    returns: FloatArray
    realized: FloatArray

    def __post_init__(self) -> None:
        for name in ("returns", "realized"):
            values = np.array(getattr(self, name), dtype=np.float64)
            if values.ndim != 1 or not np.all(np.isfinite(values)):
                raise DataError(f"{name} must be a one-dimensional array of finite numbers")
            values.flags.writeable = False
            object.__setattr__(self, name, values)
        if self.returns.size != self.realized.size:
            raise DataError(
                f"{self.returns.size} returns but {self.realized.size} realized variances"
            )
        if np.any(self.realized < 0.0):
            raise DataError("realized variances must not be negative")

    @classmethod
    def from_returns(cls, returns: npt.ArrayLike) -> VarianceData:
        """Use squared returns as the realized variance."""
        r = np.asarray(returns, dtype=np.float64)
        return cls(returns=r, realized=r**2)

    def __len__(self) -> int:
        return int(self.returns.size)

    def part(self, start: int, stop: int) -> VarianceData:
        """Observations ``start..stop-1``."""
        return VarianceData(self.returns[start:stop], self.realized[start:stop])


class FittedForecaster(Protocol):
    """A forecaster with its parameters fixed."""

    def one_step(self, data: VarianceData) -> FloatArray:
        """``n + 1`` forecasts; entry ``t`` uses observations before ``t`` only."""


class Forecaster(Protocol):
    """A forecaster configuration."""

    def fit(self, data: VarianceData) -> FittedForecaster | NotComputable:
        """Estimate the forecaster on training data."""


class RollingVariance(Config):
    """Mean of the last ``window`` realized variances."""

    kind: Literal["rolling"] = "rolling"
    window: Annotated[int, Field(ge=1)]

    def fit(self, data: VarianceData) -> RollingVariance:
        """Return itself; nothing is estimated."""
        return self

    def one_step(self, data: VarianceData) -> FloatArray:
        """Forecasts; the first ``window`` are NaN."""
        out = np.full(len(data) + 1, np.nan)
        if len(data) >= self.window:
            windows = np.lib.stride_tricks.sliding_window_view(data.realized, self.window)
            out[self.window :] = windows.mean(axis=1)
        return out


class LastValue(Config):
    """The previous realized variance."""

    kind: Literal["last-value"] = "last-value"

    def fit(self, data: VarianceData) -> LastValue:
        """Return itself; nothing is estimated."""
        return self

    def one_step(self, data: VarianceData) -> FloatArray:
        """Forecasts; the first is NaN."""
        return np.concatenate([[np.nan], data.realized])


class HistoricalMean(Config):
    """Mean of all earlier realized variances."""

    kind: Literal["historical-mean"] = "historical-mean"

    def fit(self, data: VarianceData) -> HistoricalMean:
        """Return itself; the mean keeps growing with the history."""
        return self

    def one_step(self, data: VarianceData) -> FloatArray:
        """Forecasts; the first is NaN."""
        means = np.cumsum(data.realized) / np.arange(1, len(data) + 1)
        return np.concatenate([[np.nan], means])


@dataclass(frozen=True)
class FittedGarch:
    """A fitted GARCH model behind the forecaster interface."""

    fit: GarchFit

    def one_step(self, data: VarianceData) -> FloatArray:
        """Forecasts from the returns; the first is the training variance."""
        return self.fit.one_step(data.returns)


class Garch(GarchConfig):
    """GARCH(1,1) or GJR-GARCH(1,1) on the returns."""

    def fit(self, data: VarianceData) -> FittedGarch | NotComputable:
        """Estimate the model, or report why it failed."""
        result = fit_garch(data.returns, self)
        return result if isinstance(result, NotComputable) else FittedGarch(result)


@dataclass(frozen=True, eq=False)
class OutOfSample:
    """Test forecasts of all folds in time order, with the fitted forecaster of each fold."""

    index: IntArray
    forecast: FloatArray
    realized: FloatArray
    fitted: tuple[FittedForecaster, ...]


def out_of_sample(
    forecaster: Forecaster, data: VarianceData, splits: Sequence[Split]
) -> OutOfSample | NotComputable:
    """Fit on each split's training data and forecast its test observations.

    Forecasts use the history from the start of the training window up to the observation before
    the forecast one, including a gap: by then those observations are known. If one fold fails,
    the whole result is "not computable" and names the fold.

    Raises:
        ConfigError: if there are no splits, or a split does not train on one contiguous window
            that ends before its contiguous test window and inside the data.
    """
    if not splits:
        raise ConfigError("at least one split is needed")
    forecasts: list[FloatArray] = []
    fitted: list[FittedForecaster] = []
    for fold, split in enumerate(splits):
        for name, index in (("training", split.train), ("test", split.test)):
            if index.size == 0 or np.any(np.diff(index) != 1):
                raise ConfigError(f"fold {fold}: the {name} window must be contiguous")
        start, stop = int(split.train[0]), int(split.test[-1]) + 1
        if split.train[-1] >= split.test[0] or start < 0 or stop > len(data):
            raise ConfigError(f"fold {fold}: training data must come before the test data")
        fit = forecaster.fit(data.part(start, int(split.train[-1]) + 1))
        if isinstance(fit, NotComputable):
            return NotComputable(reason=f"fold {fold}: {fit.reason}")
        values = fit.one_step(data.part(start, stop))[split.test - start]
        if np.any(np.isnan(values)):
            return NotComputable(reason=f"fold {fold}: too little history for the first forecasts")
        forecasts.append(values)
        fitted.append(fit)
    index = np.concatenate([split.test for split in splits])
    return OutOfSample(index, np.concatenate(forecasts), data.realized[index], tuple(fitted))
