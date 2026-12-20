"""Stationary bootstrap confidence intervals (FR-V5), after Politis and Romano (1994).

The stationary bootstrap resamples a series in blocks whose lengths are geometric with mean
``L`` (``mean_block_length``), each starting at a uniformly drawn index and wrapping around the
end of the series. Resampled series are stationary, and blocks keep short-range dependence.

Resample ``t`` of row ``b``: with probability ``p = 1 / L`` (always at ``t = 0``) a new block
starts at an index drawn uniformly from ``0..n-1``; otherwise the index is the previous one plus
one, modulo ``n``.

The interval is the percentile interval: the ``(1 - c) / 2`` and ``(1 + c) / 2`` quantiles of the
statistic over the resamples (numpy's default linear interpolation), for confidence ``c``.

Statistics are per observation, never annualized: ``mean``, ``sd`` (sample standard deviation,
``ddof = 1``) and ``sharpe`` (mean over sd).

Block length: ``mean_block_length`` if given, otherwise ``n ** (1 / 3)``. The cube root follows
the rate of the optimal block length (Politis and White, 2004) but not its constant; it is a
convention, recorded in the result. The data-driven Politis and White choice is not implemented.

Not computable: fewer than ``min_observations`` observations, a constant series, or any
resample on which the statistic has no value (``sharpe`` on a constant resample).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Annotated, Literal

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, Field, model_validator

from systokardia.core.config import Config
from systokardia.core.errors import ConfigError, DataError
from systokardia.core.hashing import canonical_json, config_hash
from systokardia.core.rng import RunRng
from systokardia.validation.labels import IntArray
from systokardia.validation.results import NotComputable

FloatArray = npt.NDArray[np.float64]
Statistic = Literal["mean", "sd", "sharpe"]
REPORT_VERSION: Literal[1] = 1
#: Default stream name for the resampling draws.
STREAM = "validation.bootstrap"
#: Index cells generated at a time, to bound memory.
CHUNK_CELLS = 1 << 22


def _mean(rows: FloatArray) -> FloatArray:
    return rows.mean(axis=-1)


def _sd(rows: FloatArray) -> FloatArray:
    return rows.std(axis=-1, ddof=1)


def _sharpe(rows: FloatArray) -> FloatArray:
    sd = _sd(rows)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(sd > 0, _mean(rows) / np.where(sd > 0, sd, 1.0), np.nan)


STATISTICS: dict[str, Callable[[FloatArray], FloatArray]] = {
    "mean": _mean,
    "sd": _sd,
    "sharpe": _sharpe,
}


class BootstrapConfig(Config):
    """Statistic, confidence level, number of resamples, block length and minimum sample."""

    statistic: Statistic
    confidence: Annotated[float, Field(gt=0.5, lt=1.0)] = 0.95
    n_resamples: Annotated[int, Field(ge=100)] = 2000
    mean_block_length: Annotated[float, Field(ge=1.0)] | None = None
    min_observations: Annotated[int, Field(ge=3)] = 20

    @model_validator(mode="after")
    def _finite(self) -> BootstrapConfig:
        if self.mean_block_length is not None and not np.isfinite(self.mean_block_length):
            raise ValueError("mean_block_length must be finite")
        return self


class BootstrapInterval(BaseModel):
    """A percentile interval for one statistic, with everything needed to reproduce it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    version: Literal[1] = REPORT_VERSION
    config: BootstrapConfig
    seed: int
    stream: str
    n_observations: int
    mean_block_length: float
    block_length_rule: Literal["given", "cube_root"]
    estimate: float
    lower: float
    upper: float

    def canonical_json(self) -> str:
        """Return the canonical JSON of this interval."""
        return canonical_json(self)

    def digest(self) -> str:
        """Return the SHA-256 hex digest of this interval."""
        return config_hash(self)


def stationary_indices(
    n: int, mean_block_length: float, n_resamples: int, rng: np.random.Generator
) -> IntArray:
    """Resample indices of the stationary bootstrap, one row per resample.

    Raises:
        ConfigError: if ``n < 1`` or the block length is below 1 or above ``n``.
    """
    if n < 1:
        raise ConfigError(f"the stationary bootstrap needs at least one observation, got {n}")
    if not 1.0 <= mean_block_length <= n:
        raise ConfigError(f"mean_block_length must be in [1, {n}], got {mean_block_length}")
    p = 1.0 / mean_block_length
    t = np.arange(n, dtype=np.int64)
    rows: list[IntArray] = []
    chunk = max(1, CHUNK_CELLS // n)
    for done in range(0, n_resamples, chunk):
        b = min(chunk, n_resamples - done)
        start = rng.integers(0, n, size=(b, n), dtype=np.int64)
        new = rng.random((b, n)) < p
        new[:, 0] = True
        block_t = np.maximum.accumulate(np.where(new, t, 0), axis=1)
        first = np.take_along_axis(start, block_t, axis=1)
        rows.append((first + t - block_t) % n)
    return np.concatenate(rows, axis=0)


def stationary_bootstrap(
    values: npt.ArrayLike, config: BootstrapConfig, rng: RunRng, stream: str = STREAM
) -> BootstrapInterval | NotComputable:
    """Percentile interval of ``config.statistic`` for ``values`` by the stationary bootstrap.

    Draws come from the named ``stream`` of ``rng``, so the result depends only on the data,
    the configuration, the seed and the stream name.

    Raises:
        DataError: if the values are not a one-dimensional array of finite numbers.
        ConfigError: if the given block length exceeds the number of observations.
    """
    x = np.asarray(values, dtype=np.float64)
    if x.ndim != 1:
        raise DataError(f"bootstrap values must be one-dimensional, got {x.ndim} dimensions")
    if not np.all(np.isfinite(x)):
        raise DataError("bootstrap values must be finite numbers")
    n = int(x.size)
    if n < config.min_observations:
        return NotComputable(
            reason=f"{n} observations, fewer than min_observations ({config.min_observations})"
        )
    if np.ptp(x) == 0.0:
        return NotComputable(reason="the series is constant")
    if config.mean_block_length is None:
        length, rule = float(n) ** (1.0 / 3.0), "cube_root"
    else:
        length, rule = config.mean_block_length, "given"
    statistic = STATISTICS[config.statistic]
    estimate = float(statistic(x))
    indices = stationary_indices(n, length, config.n_resamples, rng.generator(stream))
    stats = statistic(x[indices])
    missing = int(np.count_nonzero(~np.isfinite(stats)))
    if missing:
        return NotComputable(
            reason=f"{config.statistic} has no value on {missing} of {config.n_resamples} resamples"
        )
    tail = (1.0 - config.confidence) / 2.0
    lower, upper = np.quantile(stats, [tail, 1.0 - tail])
    return BootstrapInterval(
        config=config,
        seed=rng.seed,
        stream=stream,
        n_observations=n,
        mean_block_length=length,
        block_length_rule=rule,
        estimate=estimate,
        lower=float(lower),
        upper=float(upper),
    )
