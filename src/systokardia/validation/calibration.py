"""Calibration of point forecasts by the Mincer-Zarnowitz regression (FR-V8).

After Mincer and Zarnowitz (1969). The realized value ``y`` is regressed on the forecast ``f``::

    y[t] = a + b * f[t] + e[t]

A calibrated forecast has ``a = 0`` and ``b = 1``. Both are tested together with a Wald test, not
one by one, because the two estimates are strongly correlated.

Covariance. Forecasts ``h`` steps ahead made every step overlap, so their errors are correlated.
With regressors ``x[t]``, errors ``u[t]`` and ``g[t] = x[t] * u[t]`` minus its mean::

    w[j] = 1 - j / (L + 1)
    S = C[0] + sum(j = 1..L) w[j] * (C[j] + C[j]'),   C[j] = sum(g[t] g[t-j]')
    V = n / (n - 2) * (X'X)^-1 S (X'X)^-1
    W = (est - (0, 1))' V^-1 (est - (0, 1))

This is the Bartlett kernel of Newey and West (1987) with a degrees-of-freedom factor. Three
choices keep the false-alarm rate near its nominal level (docs/METHODOLOGY.md has the rates):

- ``L`` is ``lags`` if given, otherwise the larger of ``2 * (h - 1)`` and
  ``floor(1.3 * sqrt(n))``. The second is the bandwidth recommended by Lazarus, Lewis, Stock and
  Watson (2018).
- A long bandwidth makes ``V`` itself uncertain. It has about ``K = n / (1 + 2 * sum(w[j] ** 2))``
  degrees of freedom, so ``W * (K - 1) / (2 * K)`` is compared with the F distribution with 2 and
  ``K - 1`` degrees of freedom. This approximates the fixed-b critical values that they advise.
- The test uses the errors under the hypothesis, ``u = y - f``. The standard errors that are
  reported use the regression residuals, as usual, so they describe the estimates.

Weighting. ``level`` is the regression above. ``weighted`` divides it by the forecast::

    y[t] / f[t] = a * (1 / f[t]) + b + e[t] / f[t]

It is meant for variance forecasts, whose errors grow with the level: a few turbulent periods
dominate the ``level`` regression. This is the generalised least squares form of Patton and
Sheppard (2009), who found it more powerful in simulations. The hypothesis is unchanged, and it
needs only that the realized value is unbiased given the forecast.

A regression of ``ln(y)`` on ``ln(f)`` is deliberately not offered. The mean of a logarithm lies
below the logarithm of the mean, so with a noisy realized variance the log regression rejects a
forecast that is exactly right (Patton and Sheppard, 2009, section 2.2).

A high p-value is not proof of calibration. On a short sample it can also mean that the test could
not tell, which is why the standard errors belong next to it.

Not computable: fewer than ``min_observations`` pairs, too few for the lags, a constant forecast,
residuals that are zero, or a forecast at or below zero with ``weighted``.
"""

from __future__ import annotations

import math
from typing import Annotated, Literal

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, Field, model_validator

from systokardia.core.config import Config
from systokardia.core.errors import DataError
from systokardia.core.hashing import canonical_json, config_hash
from systokardia.validation.results import NotComputable

REPORT_VERSION: Literal[1] = 1
FloatArray = npt.NDArray[np.float64]


class CalibrationConfig(Config):
    """Forecast horizon, number of autocovariance lags and minimum sample."""

    horizon: Annotated[int, Field(ge=1)] = 1
    lags: Annotated[int, Field(ge=0)] | None = None
    min_observations: Annotated[int, Field(ge=10)] = 100

    @model_validator(mode="after")
    def _enough_lags(self) -> CalibrationConfig:
        if self.lags is not None and self.lags < self.horizon - 1:
            raise ValueError(f"lags must be at least horizon - 1 ({self.horizon - 1})")
        return self


class CalibrationResult(BaseModel):
    """Estimates, standard errors and the joint test of intercept 0 and slope 1."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    version: Literal[1] = REPORT_VERSION
    config: CalibrationConfig
    weighting: Literal["level", "weighted"]
    n_observations: int
    lags: int
    effective_dof: float
    intercept: float
    slope: float
    se_intercept: float
    se_slope: float
    wald: float
    p_value: float

    def canonical_json(self) -> str:
        """Return the canonical JSON of this result."""
        return canonical_json(self)

    def digest(self) -> str:
        """Return the SHA-256 hex digest of this result."""
        return config_hash(self)


def _covariance(x: FloatArray, errors: FloatArray, bread: FloatArray, lags: int) -> FloatArray:
    """Newey-West covariance of the estimates, for the given regression errors.

    The Bartlett sum over ``L`` lags equals the mean over ``L + 1`` of the products of all moving
    sums of ``L + 1`` scores, with zeros before and after the sample. That form needs no loop.
    """
    n = errors.size
    scores = x * errors[:, None]
    scores = scores - scores.mean(axis=0)
    pad = np.zeros((lags + 1, scores.shape[1]))
    total = np.cumsum(np.vstack([pad, scores, pad[:lags]]), axis=0)
    moving = total[lags + 1 :] - total[: -(lags + 1)]
    middle = moving.T @ moving / (lags + 1)
    result: FloatArray = n / (n - 2) * bread @ middle @ bread
    return result


def mincer_zarnowitz(
    realized: npt.ArrayLike,
    forecast: npt.ArrayLike,
    config: CalibrationConfig,
    *,
    weighting: Literal["level", "weighted"],
) -> CalibrationResult | NotComputable:
    """Test jointly that ``forecast`` has intercept 0 and slope 1 for ``realized``.

    Raises:
        DataError: if the inputs are not finite series of equal length.
    """
    y = np.asarray(realized, dtype=np.float64)
    f = np.asarray(forecast, dtype=np.float64)
    if y.ndim != 1 or y.shape != f.shape:
        raise DataError("realized values and forecasts must be one-dimensional and of equal length")
    if not (np.all(np.isfinite(y)) and np.all(np.isfinite(f))):
        raise DataError("realized values and forecasts must be finite numbers")
    n, h = int(y.size), config.horizon
    if n < config.min_observations:
        return NotComputable(
            reason=f"{n} forecasts, fewer than min_observations ({config.min_observations})"
        )
    rule = max(2 * (h - 1), math.floor(1.3 * math.sqrt(n)))
    lags = rule if config.lags is None else config.lags
    if n < 4 * (lags + 1):
        return NotComputable(reason=f"{n} forecasts are too few for {lags} lags")
    if np.ptp(f) == 0.0:
        return NotComputable(reason="the forecast is constant, so its slope has no value")
    bad = int(np.count_nonzero(f <= 0.0))
    if weighting == "weighted" and bad:
        return NotComputable(
            reason=f"the weighted regression needs positive forecasts; {bad} of {n} are not"
        )
    # Working in units of the forecast's size keeps the matrices well conditioned for variances
    # near 1e-8. The slope and the test do not depend on the unit; the intercept is scaled back.
    unit = float(np.sqrt(np.mean(f**2)))
    y, f = y / unit, f / unit
    weight = 1.0 / f if weighting == "weighted" else np.ones(n)
    x = np.column_stack([weight, f * weight])
    target = y * weight
    bread = np.linalg.inv(x.T @ x)
    estimate = bread @ (x.T @ target)
    residual = target - x @ estimate
    if float(np.abs(residual).max()) <= 1e-12 * float(np.abs(target).max()):
        return NotComputable(reason="the regression fits exactly, so it has no error variance")
    under_null = _covariance(x, (y - f) * weight, bread, lags)
    gap = estimate - np.array([0.0, 1.0])
    wald = float(gap @ np.linalg.solve(under_null, gap))
    kernel = 1.0 - np.arange(1, lags + 1) / (lags + 1)
    dof = n / (1.0 + 2.0 * float(np.sum(kernel**2)))
    # The upper tail of F(2, d) has the closed form (1 + 2 x / d) ** (-d / 2).
    d = dof - 1.0
    p_value = math.exp(-d / 2.0 * math.log1p(wald / dof))
    errors = np.sqrt(np.diag(_covariance(x, residual, bread, lags)))
    return CalibrationResult(
        config=config,
        weighting=weighting,
        n_observations=n,
        lags=lags,
        effective_dof=dof,
        intercept=float(estimate[0]) * unit,
        slope=float(estimate[1]),
        se_intercept=float(errors[0]) * unit,
        se_slope=float(errors[1]),
        wald=wald,
        p_value=p_value,
    )
