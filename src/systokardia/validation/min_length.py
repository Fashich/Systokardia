"""Minimum track record length and minimum backtest length (FR-V7).

Units: lengths are in observations and Sharpe ratios are per observation, as in
:mod:`systokardia.validation.dsr`. An annualized Sharpe ratio must be divided by
``sqrt(periods_per_year)`` first. ``periods_per_year`` only adds the length in years.

Minimum track record length (Bailey and Lopez de Prado, 2012): the number of observations at
which the probabilistic Sharpe ratio against ``benchmark`` reaches ``confidence``, holding the
Sharpe ratio ``SR``, skewness ``g3`` and raw kurtosis ``g4`` at their observed values::

    n = 1 + (1 - g3 * SR + (g4 - 1) / 4 * SR ** 2) * (Phi^-1(confidence) / (SR - benchmark)) ** 2

Minimum backtest length (Bailey, Borwein, Lopez de Prado and Zhu, 2014): the number of
observations below which the best of ``N`` independent trials of no skill is expected to show a
Sharpe ratio of ``target_sharpe`` or more. A Sharpe ratio estimated from ``n`` observations of no
skill has variance of about ``1 / n``, so its expected maximum over ``N`` trials is
``z(N) / sqrt(n)`` and::

    n = (z(N) / target_sharpe) ** 2

where ``z(N)`` is :func:`~systokardia.validation.dsr.expected_max_sharpe` at unit variance. With
an annualized target the same formula gives years.

Both results are the exact real number and that number rounded up to whole observations.

Not computable: a Sharpe ratio at or below the benchmark, where no length is enough; a
non-positive variance term; and a single trial, where nothing is selected.
"""

from __future__ import annotations

import math
from statistics import NormalDist
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from systokardia.core.config import Config
from systokardia.core.errors import ConfigError
from systokardia.core.hashing import canonical_json, config_hash
from systokardia.validation.dsr import ReturnMoments, expected_max_sharpe
from systokardia.validation.results import NotComputable

REPORT_VERSION: Literal[1] = 1
_NORMAL = NormalDist()
_PeriodsPerYear = Annotated[int, Field(ge=1)] | None


class TrackRecordConfig(Config):
    """Confidence level, per-observation benchmark and, for reading only, the frequency."""

    confidence: Annotated[float, Field(gt=0.5, lt=1.0)] = 0.95
    benchmark: Annotated[float, Field(allow_inf_nan=False)] = 0.0
    periods_per_year: _PeriodsPerYear = None


class BacktestLengthConfig(Config):
    """Per-observation target Sharpe ratio and, for reading only, the frequency."""

    target_sharpe: Annotated[float, Field(gt=0.0, allow_inf_nan=False)]
    periods_per_year: _PeriodsPerYear = None


class _Report(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    def canonical_json(self) -> str:
        """Return the canonical JSON of this result."""
        return canonical_json(self)

    def digest(self) -> str:
        """Return the SHA-256 hex digest of this result."""
        return config_hash(self)


class MinTrackRecord(_Report):
    """Observations needed for the observed Sharpe ratio to pass, and whether there are enough."""

    version: Literal[1] = REPORT_VERSION
    config: TrackRecordConfig
    moments: ReturnMoments
    exact_length: float
    min_observations: int
    years: float | None
    sufficient: bool


class MinBacktestLength(_Report):
    """Observations needed before the best of ``n_trials`` trials means more than luck."""

    version: Literal[1] = REPORT_VERSION
    config: BacktestLengthConfig
    n_trials: int
    exact_length: float
    min_observations: int
    years: float | None


def _years(length: float, periods_per_year: int | None) -> float | None:
    return None if periods_per_year is None else length / periods_per_year


def min_track_record_length(
    moments: ReturnMoments, config: TrackRecordConfig
) -> MinTrackRecord | NotComputable:
    """Observations at which the PSR of these moments reaches the confidence level."""
    sharpe = moments.sharpe
    if sharpe <= config.benchmark:
        return NotComputable(
            reason=f"the Sharpe ratio {sharpe:.6g} is not above the benchmark "
            f"{config.benchmark:.6g}, so no length is enough"
        )
    term = 1.0 - moments.skewness * sharpe + (moments.kurtosis - 1.0) / 4.0 * sharpe**2
    if not term > 0.0:
        return NotComputable(
            reason=f"the variance term 1 - g3*SR + (g4-1)/4*SR^2 is {term:.6g}, not positive"
        )
    z = _NORMAL.inv_cdf(config.confidence)
    length = 1.0 + term * (z / (sharpe - config.benchmark)) ** 2
    needed = math.ceil(length)
    return MinTrackRecord(
        config=config,
        moments=moments,
        exact_length=length,
        min_observations=needed,
        years=_years(length, config.periods_per_year),
        sufficient=moments.n_observations >= needed,
    )


def min_backtest_length(
    n_trials: int, config: BacktestLengthConfig
) -> MinBacktestLength | NotComputable:
    """Observations needed so that luck alone is not expected to reach the target.

    Raises:
        ConfigError: if ``n_trials < 1``.
    """
    if n_trials < 1:
        raise ConfigError(f"n_trials must be at least 1, got {n_trials}")
    if n_trials == 1:
        return NotComputable(reason="1 trial, so nothing is selected; at least 2 are needed")
    length = (expected_max_sharpe(n_trials, 1.0) / config.target_sharpe) ** 2
    return MinBacktestLength(
        config=config,
        n_trials=n_trials,
        exact_length=length,
        min_observations=math.ceil(length),
        years=_years(length, config.periods_per_year),
    )
