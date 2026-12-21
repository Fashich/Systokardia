"""Probability of backtest overfitting by combinatorially symmetric cross-validation (FR-V4).

After Bailey, Borwein, Lopez de Prado and Zhu (2017). The input is a ``T`` by ``N`` matrix of
returns, one column per trial, on the same observations. The rows form ``S`` contiguous blocks
(``n_blocks``, even; :func:`numpy.array_split`, so block sizes differ by at most one). Every
choice of ``S / 2`` blocks is one in-sample set, its complement the out-of-sample set: ``C(S,
S/2)`` combinations, in lexicographic order of their in-sample blocks.

For each combination the trial with the best in-sample performance is selected, and its
out-of-sample performance is ranked among all ``N`` trials (rank 1 is the worst, ties get the
average rank). With relative rank ``w = rank / (N + 1)`` the logit is ``ln(w / (1 - w))``. A
logit at or below zero means the in-sample winner did no better than the out-of-sample median.
PBO is the share of combinations with a logit at or below zero.

Performance is the per-observation Sharpe ratio (mean over sample standard deviation,
``ddof = 1``) or the mean return (``metric``). Block sums are formed from columns centred on their
full-sample mean (the mean is added back), which keeps the variance sums accurate, and every
column goes through the same operations, so identical columns give identical numbers.

Ties: if several trials share the best in-sample value, their relative ranks are averaged
before the logit is taken. So the result does not depend on the order of the trials. With all
trials identical every relative rank is one half, every logit is zero and PBO is 1: when the
trials cannot be told apart, selection gains nothing over the median.

Performance degradation: for each combination the in-sample value of the selection and its
out-of-sample value (averaged over tied selections), the least-squares slope and intercept of
out-of-sample on in-sample values, and the share of combinations with an out-of-sample value
below zero.

Combination counts grow fast, so ``n_blocks`` is capped at :data:`MAX_BLOCKS` (``C(16, 8) =
12870`` combinations). The cap and the count are part of the result.

Not computable: fewer than two trials, fewer than ``2 * S`` observations, or, for the Sharpe
ratio, a trial that is constant on some in-sample or out-of-sample set.
"""

from __future__ import annotations

import itertools
from math import comb
from typing import Annotated, Literal

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, Field, model_validator

from systokardia.core.config import Config
from systokardia.core.errors import DataError
from systokardia.core.hashing import canonical_json, config_hash
from systokardia.validation.labels import IntArray
from systokardia.validation.results import NotComputable

REPORT_VERSION: Literal[1] = 1
#: Largest number of blocks a configuration may ask for.
MAX_BLOCKS = 16
FloatArray = npt.NDArray[np.float64]


class PboConfig(Config):
    """Number of blocks ``S`` (even, at most :data:`MAX_BLOCKS`) and the performance metric."""

    n_blocks: Annotated[int, Field(ge=2, le=MAX_BLOCKS)] = MAX_BLOCKS
    metric: Literal["sharpe", "mean"] = "sharpe"

    @model_validator(mode="after")
    def _even(self) -> PboConfig:
        if self.n_blocks % 2:
            raise ValueError(f"n_blocks must be even, got {self.n_blocks}")
        return self


class Degradation(BaseModel):
    """In-sample against out-of-sample performance of the selected trial, per combination."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    in_sample: tuple[float, ...]
    out_of_sample: tuple[float, ...]
    slope: float | None
    intercept: float | None
    prob_oos_loss: float


class PboReport(BaseModel):
    """PBO, the logit of every combination and the performance degradation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    version: Literal[1] = REPORT_VERSION
    config: PboConfig
    n_observations: int
    n_trials: int
    n_combinations: int
    max_blocks: int = MAX_BLOCKS
    pbo: float
    logits: tuple[float, ...]
    degradation: Degradation

    def canonical_json(self) -> str:
        """Return the canonical JSON of this report."""
        return canonical_json(self)

    def digest(self) -> str:
        """Return the SHA-256 hex digest of this report."""
        return config_hash(self)


def _performance(
    total: FloatArray, squares: FloatArray, count: IntArray, offset: FloatArray, metric: str
) -> FloatArray | None:
    """Mean or Sharpe ratio from centred sums over ``count`` rows, plus the centring ``offset``.

    Returns ``None`` if a Sharpe ratio has no value.
    """
    centred_mean = total / count
    mean: FloatArray = centred_mean + offset
    if metric == "mean":
        return mean
    variance = (squares - count * centred_mean**2) / (count - 1)
    if np.any(variance <= 0.0):
        return None
    result: FloatArray = mean / np.sqrt(variance)
    return result


def _relative_rank(values: FloatArray, chosen: FloatArray) -> float:
    """Average relative rank ``rank / (N + 1)`` of the chosen values among ``values``."""
    n = values.size
    below = (values[None, :] < chosen[:, None]).sum(axis=1)
    equal = (values[None, :] == chosen[:, None]).sum(axis=1)
    return float(np.mean((below + (equal + 1) / 2.0) / (n + 1)))


def pbo(returns: npt.ArrayLike, config: PboConfig) -> PboReport | NotComputable:
    """Probability of backtest overfitting of the trials in the columns of ``returns``.

    Raises:
        DataError: if the returns are not a two-dimensional array of finite numbers.
    """
    x = np.asarray(returns, dtype=np.float64)
    if x.ndim != 2:
        raise DataError(f"returns must be a T by N matrix, got {x.ndim} dimensions")
    if not np.all(np.isfinite(x)):
        raise DataError("returns must be finite numbers")
    t, n = x.shape
    s = config.n_blocks
    if n < 2:
        return NotComputable(reason=f"{n} trial, at least 2 are needed")
    if t < 2 * s:
        return NotComputable(reason=f"{t} observations, fewer than 2 * n_blocks ({2 * s})")
    # Column-major storage makes every column go through the same reduction, whatever its
    # position, so results do not depend on the trial order or the input memory layout.
    x = np.asfortranarray(x)
    offset = x.mean(axis=0)
    centred = np.asfortranarray(x - offset)
    edges = np.cumsum([0] + [b.size for b in np.array_split(np.arange(t), s)])
    sums = np.stack([centred[a:b].sum(axis=0) for a, b in itertools.pairwise(edges)])
    squares = np.stack([(centred[a:b] ** 2).sum(axis=0) for a, b in itertools.pairwise(edges)])
    counts = np.diff(edges)

    masks = np.zeros((comb(s, s // 2), s), dtype=bool)
    for row, chosen in enumerate(itertools.combinations(range(s), s // 2)):
        masks[row, list(chosen)] = True
    sides = []
    for side in (masks, ~masks):
        total = np.zeros((side.shape[0], n))
        square = np.zeros((side.shape[0], n))
        for b in range(s):
            total = total + np.where(side[:, b, None], sums[b], 0.0)
            square = square + np.where(side[:, b, None], squares[b], 0.0)
        count = (side * counts).sum(axis=1)[:, None]
        perf = _performance(total, square, count, offset, config.metric)
        if perf is None:
            return NotComputable(
                reason="a trial is constant on an in-sample or out-of-sample set, so its "
                "Sharpe ratio has no value"
            )
        sides.append(perf)
    in_perf, out_perf = sides

    logits: list[float] = []
    in_values: list[float] = []
    out_values: list[float] = []
    for is_row, oos_row in zip(in_perf, out_perf, strict=True):
        best = is_row == is_row.max()
        w = _relative_rank(oos_row, oos_row[best])
        logits.append(float(np.log(w / (1.0 - w))))
        in_values.append(float(is_row.max()))
        out_values.append(float(oos_row[best].mean()))

    xs, ys = np.array(in_values), np.array(out_values)
    slope = intercept = None
    if np.ptp(xs) > 0.0:
        fitted_slope, fitted_intercept = np.polyfit(xs, ys, 1)
        slope, intercept = float(fitted_slope), float(fitted_intercept)
    return PboReport(
        config=config,
        n_observations=t,
        n_trials=n,
        n_combinations=comb(s, s // 2),
        pbo=float(np.mean(np.array(logits) <= 0.0)),
        logits=tuple(logits),
        degradation=Degradation(
            in_sample=tuple(in_values),
            out_of_sample=tuple(out_values),
            slope=slope,
            intercept=intercept,
            prob_oos_loss=float(np.mean(ys < 0.0)),
        ),
    )
