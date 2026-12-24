"""Tests for forecast losses and the Diebold-Mariano test (P1-16, FR-V8).

Loss differences are hand-written or synthetic, drawn from seeded streams.

Rejection rates of the two-sided 5% test were measured once with equal expected losses (2000
series each): 4.7% and 5.2% for independent differences with n = 100 and 500, but 10.5% and 9.3%
for AR(1) differences with coefficient 0.5. The Bartlett variance is too small for dependent
differences, a known property that is documented; ignoring the dependence is much worse.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
from pydantic import ValidationError

from systokardia.core import DataError
from systokardia.core.rng import RunRng
from systokardia.validation import (
    DieboldMarianoConfig,
    DieboldMarianoResult,
    NotComputable,
    diebold_mariano,
    qlike,
    squared_error,
)


def dm(a: np.ndarray, b: np.ndarray, **config: object) -> DieboldMarianoResult:
    result = diebold_mariano(a, b, DieboldMarianoConfig.model_validate(config))
    assert isinstance(result, DieboldMarianoResult)
    return result


def rejection_rate(phi: float, lags: int | None) -> float:
    shocks = RunRng(2026).generator("test-data-dm").standard_normal((2000, 200))
    d = np.zeros_like(shocks)
    for t in range(1, 200):
        d[:, t] = phi * d[:, t - 1] + shocks[:, t]
    zeros = np.zeros(100)
    return float(np.mean([dm(x, zeros, lags=lags).p_two_sided <= 0.05 for x in d[:, 100:]]))


# Losses


def test_losses_by_hand() -> None:
    np.testing.assert_allclose(squared_error([1.0, 4.0], [2.0, 1.0]), [1.0, 9.0])
    loss = qlike([1.0, 0.0], [2.0, 1.0])
    assert not isinstance(loss, NotComputable)
    np.testing.assert_allclose(loss, [math.log(2.0) + 0.5, 0.0])


def test_qlike_is_lowest_at_the_true_value() -> None:
    grid = np.linspace(0.5, 4.0, 351)
    loss = qlike(np.full(grid.size, 2.0), grid)
    assert not isinstance(loss, NotComputable)
    assert grid[loss.argmin()] == pytest.approx(2.0)


def test_qlike_needs_positive_forecasts() -> None:
    assert qlike([1.0, 1.0, 1.0], [0.0, -1.0, 1.0]) == NotComputable(
        reason="QLIKE needs positive forecasts; 2 of 3 are not"
    )


@pytest.mark.parametrize(("a", "b"), [([1.0], [1.0, 2.0]), ([math.nan], [1.0]), ([[1.0]], [[1.0]])])
def test_bad_series_are_refused(a: list[float], b: list[float]) -> None:
    with pytest.raises(DataError):
        squared_error(a, b)
    with pytest.raises(DataError):
        diebold_mariano(a, b, DieboldMarianoConfig())


# Diebold-Mariano


def test_statistic_by_hand() -> None:
    # d = 1, 2, 6: mean 3, c0 = 14/3, c1 = -1/3. With 2 degrees of freedom the t distribution
    # is F(t) = 1/2 + t / (2 sqrt(2 + t^2)).
    d, zero = np.array([1.0, 2.0, 6.0]), np.zeros(3)
    plain = dm(d, zero, lags=0, min_observations=3)
    t = 3.0 / math.sqrt(14.0 / 9.0) * math.sqrt(2.0 / 3.0)
    assert plain.statistic == pytest.approx(t)
    cdf = 0.5 + t / (2.0 * math.sqrt(2.0 + t * t))
    assert plain.p_a_better == pytest.approx(cdf)
    assert plain.p_two_sided == pytest.approx(2.0 * (1.0 - cdf))
    # One Bartlett lag has weight 1/2: v = 14/3 + 2 * 1/2 * (-1/3) = 13/3.
    lagged = dm(d, zero, lags=1, min_observations=3)
    assert lagged.statistic == pytest.approx(3.0 / math.sqrt(13.0 / 9.0) * math.sqrt(2.0 / 3.0))


def test_horizon_changes_only_the_correction() -> None:
    d = RunRng(1).generator("test-data").standard_normal(20) + 0.5
    one, two = dm(d, np.zeros(20), lags=3), dm(d, np.zeros(20), lags=3, horizon=2)
    # (20 + 1 - 2) / 20 = 0.95 for h = 1 and (20 + 1 - 4 + 2/20) / 20 = 0.855 for h = 2.
    assert two.statistic / one.statistic == pytest.approx(math.sqrt(0.855 / 0.95))


def test_default_lags() -> None:
    d = RunRng(2).generator("test-data").standard_normal(100)
    assert dm(d, np.zeros(100)).lags == 4
    assert dm(d, np.zeros(100), horizon=10).lags == 9


def test_swapping_the_forecasts_flips_the_sign() -> None:
    g = RunRng(3).generator("test-data")
    a, b = g.random(60), g.random(60) + 0.3
    forward, backward = dm(a, b), dm(b, a)
    assert forward.statistic == pytest.approx(-backward.statistic)
    assert forward.p_two_sided == pytest.approx(backward.p_two_sided)
    assert forward.p_a_better == pytest.approx(1.0 - backward.p_a_better)
    assert forward.p_a_better < 0.01
    assert forward.mean_difference < 0.0


def test_rejection_rate_with_equal_expected_losses() -> None:
    # Binomial sd at 5% and 2000 series is 0.5%, so the first band is about 3 sd.
    assert 0.035 <= rejection_rate(0.0, None) <= 0.065
    dependent = rejection_rate(0.5, None)
    assert 0.07 <= dependent <= 0.14
    assert rejection_rate(0.5, 0) > dependent + 0.05


def test_not_computable_cases() -> None:
    x = RunRng(4).generator("test-data").random(30)
    config = DieboldMarianoConfig()
    assert diebold_mariano(x, x, config) == NotComputable(
        reason="the two forecasts have identical losses"
    )
    flat = diebold_mariano(np.full(30, 2.0), np.ones(30), config)
    assert flat == NotComputable(reason="the loss difference is constant")
    short = diebold_mariano(x[:19], np.zeros(19), config)
    assert short == NotComputable(reason="19 losses, fewer than min_observations (20)")
    lags = diebold_mariano(x, np.zeros(30), DieboldMarianoConfig(lags=30))
    assert isinstance(lags, NotComputable)
    assert "too few for 30 lags" in lags.reason


def test_result_is_versioned_and_deterministic() -> None:
    d = RunRng(5).generator("test-data").standard_normal(50)
    assert dm(d, np.zeros(50)).digest() == dm(d, np.zeros(50)).digest()
    assert json.loads(dm(d, np.zeros(50)).canonical_json())["version"] == 1


@pytest.mark.parametrize(
    "fields", [{"horizon": 0}, {"horizon": 4, "lags": 2}, {"min_observations": 2}, {"other": 1}]
)
def test_bad_configs_are_rejected(fields: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        DieboldMarianoConfig.model_validate(fields)
