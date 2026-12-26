"""Tests for the Mincer-Zarnowitz calibration test (P1-43, FR-V8).

Series are synthetic and drawn from seeded streams. False-alarm rates and power are checked by the
known-answer suite (``test_validation_known_answers.py``).
"""

from __future__ import annotations

import json
import math
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError
from scipy.special import fdtrc  # type: ignore[import-untyped]

from systokardia.core import DataError
from systokardia.core.rng import RunRng
from systokardia.validation import (
    CalibrationConfig,
    CalibrationResult,
    NotComputable,
    mincer_zarnowitz,
)

Array = npt.NDArray[np.float64]
Weighting = Literal["level", "weighted"]


def series(name: str, n: int = 200) -> tuple[Array, Array]:
    """Realized variances and exactly calibrated forecasts."""
    rng = RunRng(5).generator(f"test-data-mz-{name}")
    forecast = 1e-4 * np.exp(0.5 * rng.standard_normal(n))
    return forecast * rng.standard_normal(n) ** 2, forecast


def fit(y: Any, f: Any, weighting: Weighting = "level", **config: object) -> CalibrationResult:
    result = mincer_zarnowitz(y, f, CalibrationConfig.model_validate(config), weighting=weighting)
    assert isinstance(result, CalibrationResult)
    return result


def reason(y: Any, f: Any, weighting: Weighting = "level", **config: object) -> str:
    result = mincer_zarnowitz(y, f, CalibrationConfig.model_validate(config), weighting=weighting)
    assert isinstance(result, NotComputable)
    return result.reason


def newey_west(x: Array, errors: Array, lags: int) -> Array:
    """The covariance as the module's docstring states it, term by term."""
    n = errors.size
    g = x * errors[:, None]
    g = g - g.mean(axis=0)
    total = np.zeros((2, 2))
    for t in range(n):
        total += np.outer(g[t], g[t])
        for j in range(1, min(lags, t) + 1):
            product = np.outer(g[t], g[t - j])
            total += (1 - j / (lags + 1)) * (product + product.T)
    bread = np.linalg.inv(x.T @ x)
    covariance: Array = n / (n - 2) * bread @ total @ bread
    return covariance


@pytest.mark.parametrize("weighting", ["level", "weighted"])
@pytest.mark.parametrize("lags", [0, 1, 7])
def test_estimates_errors_and_p_value_follow_the_formulas(weighting: Weighting, lags: int) -> None:
    y, f = (1e4 * a for a in series("formula", 120))
    w = 1 / f if weighting == "weighted" else np.ones(f.size)
    x, target = np.column_stack([w, f * w]), y * w
    estimate = np.linalg.lstsq(x, target, rcond=None)[0]
    result = fit(y, f, weighting, lags=lags)
    assert (result.intercept, result.slope) == pytest.approx(tuple(estimate))
    errors = np.sqrt(np.diag(newey_west(x, target - x @ estimate, lags)))
    assert (result.se_intercept, result.se_slope) == pytest.approx(tuple(errors))
    # The test itself uses the errors under the hypothesis.
    gap = estimate - np.array([0.0, 1.0])
    wald = float(gap @ np.linalg.inv(newey_west(x, (y - f) * w, lags)) @ gap)
    dof = 120 / (1 + 2 * sum((1 - j / (lags + 1)) ** 2 for j in range(1, lags + 1)))
    assert result.wald == pytest.approx(wald)
    assert result.effective_dof == pytest.approx(dof)
    assert result.p_value == pytest.approx(
        float(fdtrc(2, dof - 1, wald * (dof - 1) / (2 * dof))), rel=1e-9
    )


@pytest.mark.parametrize("weighting", ["level", "weighted"])
def test_known_intercept_and_slope_are_recovered(weighting: Weighting) -> None:
    _, f = series("known", 400)
    noise = RunRng(5).generator("test-data-mz-noise").standard_normal(400)
    y = 2e-5 + 1.5 * f + 1e-7 * noise
    result = fit(y, f, weighting)
    assert result.intercept == pytest.approx(2e-5, abs=5 * result.se_intercept)
    assert result.slope == pytest.approx(1.5, abs=5 * result.se_slope)
    assert result.p_value < 1e-6


@given(st.floats(1e-6, 1e6))
@settings(deadline=None, max_examples=25)
def test_the_unit_does_not_matter(scale: float) -> None:
    y, f = series("unit")
    base, scaled = fit(y, f), fit(scale * y, scale * f)
    assert scaled.p_value == pytest.approx(base.p_value, rel=1e-6)
    assert scaled.slope == pytest.approx(base.slope, rel=1e-6)
    assert scaled.intercept == pytest.approx(scale * base.intercept, rel=1e-6)


def test_the_joint_test_sees_what_single_estimates_hide() -> None:
    # Too high by a constant: the slope is right, so a test of the slope alone finds nothing.
    y, f = series("joint", 2000)
    shifted = fit(y, f + 4e-5, "weighted")
    assert abs(shifted.slope - 1.0) < 2 * shifted.se_slope
    assert shifted.p_value < 1e-6


def test_a_log_regression_would_reject_an_exact_forecast() -> None:
    # The reason why no log variant is offered: E[ln(z^2)] = -1.27, not 0.
    y, f = series("log", 500)
    assert fit(y, f, "weighted").p_value > 0.05
    assert fit(np.log(y), np.log(f)).p_value < 1e-6


def test_default_lags() -> None:
    y, f = series("lags", 400)
    assert fit(y, f).lags == math.floor(1.3 * 20)
    assert fit(y, f, horizon=22).lags == 42
    assert fit(y, f, horizon=22, lags=21).lags == 21
    with pytest.raises(ValidationError, match="horizon - 1"):
        CalibrationConfig(horizon=5, lags=3)


def test_values_that_cannot_be_computed_have_a_reason() -> None:
    y, f = series("reasons")
    assert "min_observations" in reason(y[:99], f[:99])
    assert "too few for 60 lags" in reason(y, f, lags=60)
    assert "constant" in reason(y, np.full(200, 1e-4))
    assert "fits exactly" in reason(2 * f, f)
    zero = f.copy()
    zero[3] = 0.0
    assert "1 of 200 are not" in reason(y, zero, "weighted")
    assert fit(y, zero).n_observations == 200


@pytest.mark.parametrize(
    ("y", "f", "message"),
    [
        ([1.0, 2.0], [1.0], "equal length"),
        ([[1.0]], [[1.0]], "one-dimensional"),
        ([1.0, math.nan], [1.0, 2.0], "finite"),
        ([1.0, 2.0], [1.0, math.inf], "finite"),
    ],
)
def test_bad_series_are_refused(y: Any, f: Any, message: str) -> None:
    with pytest.raises(DataError, match=message):
        mincer_zarnowitz(y, f, CalibrationConfig(), weighting="level")


def test_result_round_trips() -> None:
    result = fit(*series("json"))
    parsed = CalibrationResult.model_validate(json.loads(result.canonical_json()))
    assert parsed == result
    assert parsed.digest() == result.digest()
