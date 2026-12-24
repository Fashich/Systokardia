"""Forecast losses and the Diebold-Mariano test (FR-V8).

Losses for a variance forecast ``f`` and a realized variance ``y``::

    squared error:  (y - f) ** 2
    QLIKE:          ln(f) + y / f

Both rank forecasts consistently when ``y`` is an unbiased but noisy proxy of the true variance
(Patton, 2011). QLIKE is written without the terms that depend on ``y`` alone, so ``y = 0`` is
allowed and loss differences are unchanged; its level has no meaning by itself. It needs
``f > 0``.

Diebold-Mariano (1995) test of equal expected loss. With ``d = loss(a) - loss(b)``, mean ``m``
and autocovariances ``c[k]``, the long-run variance uses the Bartlett kernel (Newey and West,
1987) with ``L`` lags::

    v = c[0] + 2 * sum(k = 1..L) (1 - k / (L + 1)) * c[k]
    statistic = m / sqrt(v / n) * sqrt((n + 1 - 2 h + h (h - 1) / n) / n)

for forecasts ``h`` steps ahead. The last factor is the small-sample correction of Harvey,
Leybourne and Newbold (1997), and p-values come from Student's t with ``n - 1`` degrees of
freedom. They derived it for unweighted autocovariances up to lag ``h - 1``; the Bartlett kernel
is used here because its variance cannot be negative. ``L`` is ``lags`` if given, otherwise the
larger of ``h - 1`` and ``floor(4 * (n / 100) ** (2 / 9))``, a convention.

A negative statistic means that ``a`` has the lower loss.

Not computable: fewer than ``min_observations`` losses, no more losses than lags, identical
losses, or a loss difference that is constant.
"""

from __future__ import annotations

import math
from typing import Annotated, Literal

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy.special import stdtr  # type: ignore[import-untyped]

from systokardia.core.config import Config
from systokardia.core.errors import DataError
from systokardia.core.hashing import canonical_json, config_hash
from systokardia.validation.garch import FloatArray
from systokardia.validation.results import NotComputable

REPORT_VERSION: Literal[1] = 1


def _pair(a: npt.ArrayLike, b: npt.ArrayLike, names: str) -> tuple[FloatArray, FloatArray]:
    x, y = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if x.ndim != 1 or x.shape != y.shape:
        raise DataError(f"{names} must be one-dimensional and of equal length")
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        raise DataError(f"{names} must be finite numbers")
    return x, y


def squared_error(realized: npt.ArrayLike, forecast: npt.ArrayLike) -> FloatArray:
    """Squared error of each forecast.

    Raises:
        DataError: if the inputs are not finite series of equal length.
    """
    y, f = _pair(realized, forecast, "realized values and forecasts")
    return (y - f) ** 2


def qlike(realized: npt.ArrayLike, forecast: npt.ArrayLike) -> FloatArray | NotComputable:
    """QLIKE loss of each forecast; not computable if a forecast is zero or negative.

    Raises:
        DataError: if the inputs are not finite series of equal length.
    """
    y, f = _pair(realized, forecast, "realized values and forecasts")
    bad = int(np.count_nonzero(f <= 0.0))
    if bad:
        return NotComputable(reason=f"QLIKE needs positive forecasts; {bad} of {f.size} are not")
    return np.log(f) + y / f


class DieboldMarianoConfig(Config):
    """Forecast horizon, number of autocovariance lags and minimum sample."""

    horizon: Annotated[int, Field(ge=1)] = 1
    lags: Annotated[int, Field(ge=0)] | None = None
    min_observations: Annotated[int, Field(ge=3)] = 20

    @model_validator(mode="after")
    def _enough_lags(self) -> DieboldMarianoConfig:
        if self.lags is not None and self.lags < self.horizon - 1:
            raise ValueError(f"lags must be at least horizon - 1 ({self.horizon - 1})")
        return self


class DieboldMarianoResult(BaseModel):
    """The test of equal expected loss of forecasts ``a`` and ``b``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    version: Literal[1] = REPORT_VERSION
    config: DieboldMarianoConfig
    n_observations: int
    lags: int
    mean_difference: float
    statistic: float
    p_two_sided: float
    p_a_better: float

    def canonical_json(self) -> str:
        """Return the canonical JSON of this result."""
        return canonical_json(self)

    def digest(self) -> str:
        """Return the SHA-256 hex digest of this result."""
        return config_hash(self)


def diebold_mariano(
    loss_a: npt.ArrayLike, loss_b: npt.ArrayLike, config: DieboldMarianoConfig
) -> DieboldMarianoResult | NotComputable:
    """Test whether two forecasts have the same expected loss.

    ``p_a_better`` is the one-sided p-value against the alternative that ``a`` has the lower
    expected loss.

    Raises:
        DataError: if the losses are not finite series of equal length.
    """
    a, b = _pair(loss_a, loss_b, "losses")
    d = a - b
    n, h = d.size, config.horizon
    if n < config.min_observations:
        return NotComputable(
            reason=f"{n} losses, fewer than min_observations ({config.min_observations})"
        )
    rule = max(h - 1, math.floor(4.0 * (n / 100.0) ** (2.0 / 9.0)))
    lags = rule if config.lags is None else config.lags
    if n <= lags or n < 2 * h:
        return NotComputable(reason=f"{n} losses are too few for {lags} lags and horizon {h}")
    if not np.any(d):
        return NotComputable(reason="the two forecasts have identical losses")
    if np.ptp(d) == 0.0:
        return NotComputable(reason="the loss difference is constant")
    centred = d - d.mean()
    cov = [float(centred[k:] @ centred[: n - k]) / n for k in range(lags + 1)]
    variance = cov[0] + 2.0 * sum((1.0 - k / (lags + 1)) * cov[k] for k in range(1, lags + 1))
    if not variance > 0.0:  # pragma: no cover - the Bartlett variance of a varying series is > 0
        return NotComputable(reason="the long-run variance is not positive")
    correction = math.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    mean = float(d.mean())
    statistic = mean / math.sqrt(variance / n) * correction
    return DieboldMarianoResult(
        config=config,
        n_observations=n,
        lags=lags,
        mean_difference=mean,
        statistic=statistic,
        p_two_sided=min(1.0, 2.0 * float(stdtr(n - 1, -abs(statistic)))),
        p_a_better=float(stdtr(n - 1, statistic)),
    )
