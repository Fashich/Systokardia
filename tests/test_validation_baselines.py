"""Tests for the baseline variance forecasters (P1-16, FR-V8).

All returns are synthetic, drawn from seeded streams.

Parameter recovery was measured once before the tolerances were set (40 seeds, 4000 returns):
GARCH with alpha 0.08 and beta 0.90 gave mean estimates 0.081 and 0.897 with sd 0.010 and 0.013;
GJR-GARCH with alpha 0.05, gamma 0.10 and beta 0.88 gave 0.050, 0.104 and 0.877 with sd 0.012,
0.016 and 0.013. No fit failed. The tests use one seed and a tolerance of about 4 sd. On returns
with constant variance more than half of the fits end on a constraint, which is expected: there
is no volatility clustering to estimate.
"""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any, Literal

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

import systokardia.validation.garch as garch_module
from systokardia.core import ConfigError, DataError
from systokardia.core.rng import RunRng
from systokardia.validation import (
    DieboldMarianoConfig,
    DieboldMarianoResult,
    Forecaster,
    Garch,
    GarchConfig,
    GarchFit,
    HistoricalMean,
    LabeledObservations,
    LastValue,
    NotComputable,
    OutOfSample,
    RollingVariance,
    Split,
    VarianceData,
    WalkForwardConfig,
    diebold_mariano,
    fit_garch,
    out_of_sample,
    qlike,
    walk_forward,
)

Kind = Literal["garch", "gjr-garch"]
KINDS: tuple[Kind, ...] = ("garch", "gjr-garch")
FORECASTERS: tuple[Forecaster, ...] = (
    RollingVariance(window=5),
    LastValue(),
    HistoricalMean(),
    Garch(kind="garch"),
    Garch(kind="gjr-garch"),
)


def simulate(
    seed: int, n: int, omega: float, alpha: float, gamma: float, beta: float
) -> np.ndarray:
    """GARCH returns with normal shocks, after 500 discarded observations."""
    shocks = RunRng(seed).generator("test-data-garch").standard_normal(n + 500).tolist()
    s2 = omega / (1.0 - alpha - gamma / 2.0 - beta)
    out = []
    for shock in shocks:
        e = math.sqrt(s2) * shock
        out.append(e)
        s2 = omega + (alpha + gamma * (e < 0.0)) * e * e + beta * s2
    return np.array(out[500:])


def fitted(returns: np.ndarray, kind: Kind) -> GarchFit:
    result = fit_garch(returns, GarchConfig(kind=kind))
    assert isinstance(result, GarchFit)
    return result


def folds(n: int, train: int, test: int, gap: int = 0) -> tuple[Split, ...]:
    obs = LabeledObservations.from_next(np.arange(n), n)
    return walk_forward(obs, WalkForwardConfig(train_size=train, test_size=test, gap=gap))


# Simple forecasters


def test_simple_forecasts_by_hand() -> None:
    data = VarianceData(returns=np.zeros(4), realized=np.array([1.0, 3.0, 2.0, 6.0]))
    nan = math.nan
    np.testing.assert_allclose(LastValue().one_step(data), [nan, 1.0, 3.0, 2.0, 6.0])
    np.testing.assert_allclose(HistoricalMean().one_step(data), [nan, 1.0, 2.0, 2.0, 3.0])
    np.testing.assert_allclose(RollingVariance(window=2).one_step(data), [nan, nan, 2.0, 2.5, 4.0])
    assert np.isnan(RollingVariance(window=9).one_step(data)).all()


@pytest.mark.parametrize("forecaster", FORECASTERS, ids=lambda f: str(f.kind))
@settings(max_examples=15, deadline=None)
@given(cut=st.integers(1, 59), seed=st.integers(0, 2**32 - 1))
def test_forecasts_ignore_the_future(forecaster: Forecaster, cut: int, seed: int) -> None:
    train = VarianceData.from_returns(simulate(1, 300, 2e-6, 0.08, 0.0, 0.9))
    fit = forecaster.fit(train)
    assert not isinstance(fit, NotComputable)
    returns = RunRng(seed).generator("test-data").standard_normal(60) * 0.01
    changed = returns.copy()
    changed[cut:] = -7.0 * changed[cut:] + 0.02
    before = fit.one_step(VarianceData.from_returns(returns))
    after = fit.one_step(VarianceData.from_returns(changed))
    assert before.size == 61
    np.testing.assert_array_equal(before[: cut + 1], after[: cut + 1])
    assert before[cut + 1] != after[cut + 1]


# GARCH


def test_garch_parameters_are_recovered() -> None:
    fit = fitted(simulate(2026, 4000, 2e-6, 0.08, 0.0, 0.90), "garch")
    assert fit.alpha == pytest.approx(0.08, abs=0.04)
    assert fit.beta == pytest.approx(0.90, abs=0.05)
    assert fit.gamma == 0.0
    assert fit.persistence == pytest.approx(fit.alpha + fit.beta)
    assert fit.at_bound == ()


def test_gjr_garch_parameters_are_recovered() -> None:
    fit = fitted(simulate(2026, 4000, 2e-6, 0.05, 0.10, 0.88), "gjr-garch")
    assert fit.alpha == pytest.approx(0.05, abs=0.05)
    assert fit.gamma == pytest.approx(0.10, abs=0.065)
    assert fit.beta == pytest.approx(0.88, abs=0.05)
    assert fit.persistence == pytest.approx(fit.alpha + fit.gamma / 2 + fit.beta)


def test_garch_recursion_and_likelihood_match_a_plain_loop() -> None:
    returns = simulate(3, 400, 2e-6, 0.05, 0.10, 0.88)
    fit = fitted(returns, "gjr-garch")
    s2, total, expected = fit.initial_variance, 0.0, [fit.initial_variance]
    for r in returns:
        e = r - fit.mean
        total -= 0.5 * (math.log(2 * math.pi) + math.log(s2) + e * e / s2)
        s2 = fit.omega + (fit.alpha + fit.gamma * (e < 0)) * e * e + fit.beta * s2
        expected.append(s2)
    np.testing.assert_allclose(fit.one_step(returns), expected, rtol=1e-10)
    assert fit.log_likelihood == pytest.approx(total, rel=1e-10)


def test_likelihood_gradient_matches_finite_differences() -> None:
    u = RunRng(4).generator("test-data").standard_normal(300)
    up, down = np.where(u < 0, 0.0, u**2), np.where(u < 0, u**2, 0.0)
    theta = np.array([0.1, 0.05, 0.12, 0.8])
    _, gradient = garch_module._objective(theta, up, down)
    for i in range(4):
        step = np.zeros(4)
        step[i] = 1e-6
        high, _ = garch_module._objective(theta + step, up, down)
        low, _ = garch_module._objective(theta - step, up, down)
        assert gradient[i] == pytest.approx((high - low) / 2e-6, rel=1e-5)


@pytest.mark.parametrize("kind", KINDS)
def test_garch_scales_with_the_returns(kind: Kind) -> None:
    returns = simulate(5, 1000, 2e-6, 0.05, 0.10, 0.88)
    one, hundred = fitted(returns, kind), fitted(100.0 * returns, kind)
    assert hundred.alpha == pytest.approx(one.alpha, abs=1e-4)
    assert hundred.beta == pytest.approx(one.beta, abs=1e-4)
    assert hundred.omega == pytest.approx(1e4 * one.omega, rel=1e-2)
    assert one == fitted(returns, kind)


def test_a_fit_on_a_constraint_is_reported() -> None:
    names = {"omega", "alpha", "beta", "persistence"}
    noise = RunRng(8).generator("test-data").standard_normal((10, 500)) * 0.01
    bounds = [fitted(row, "garch").at_bound for row in noise]
    assert any(bounds)
    assert all(set(bound) <= names for bound in bounds)


def test_equal_squared_returns_do_not_identify_the_model() -> None:
    # Any alpha + beta with the matching omega fits alternating returns of one size equally well.
    result = fit_garch(np.tile([0.01, -0.01], 200), GarchConfig(kind="garch"))
    assert isinstance(result, NotComputable)
    assert "not identified" in result.reason


def test_failed_convergence_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    def failing(*_: Any, **__: Any) -> SimpleNamespace:
        return SimpleNamespace(success=False, fun=1.0, message="Iteration limit reached", x=None)

    monkeypatch.setattr(garch_module, "minimize", failing)
    data = VarianceData.from_returns(simulate(6, 400, 2e-6, 0.08, 0.0, 0.9))
    reason = "garch did not converge: Iteration limit reached"
    assert Garch(kind="garch").fit(data) == NotComputable(reason=reason)
    result = out_of_sample(Garch(kind="garch"), data, folds(400, 300, 50))
    assert result == NotComputable(reason=f"fold 0: {reason}")


def test_garch_needs_enough_varying_returns() -> None:
    short = fit_garch(np.arange(249.0), GarchConfig(kind="garch"))
    assert isinstance(short, NotComputable)
    assert "249 training observations" in short.reason
    flat = fit_garch(np.full(300, 0.01), GarchConfig(kind="garch"))
    assert flat == NotComputable(reason="the training series is constant")


# Out-of-sample evaluation


def test_out_of_sample_uses_each_fold_history() -> None:
    data = VarianceData(returns=np.zeros(12), realized=np.arange(12.0))
    result = out_of_sample(HistoricalMean(), data, folds(12, 4, 3, gap=1))
    assert isinstance(result, OutOfSample)
    # Fold 0 trains on 0..3 and tests 5..7; fold 1 trains on 3..6 and tests 8..10. The mean
    # runs from the training start to the observation before the forecast one.
    assert result.index.tolist() == [5, 6, 7, 8, 9, 10]
    np.testing.assert_allclose(result.forecast, [2.0, 2.5, 3.0, 5.0, 5.5, 6.0])
    np.testing.assert_array_equal(result.realized, result.index)
    assert len(result.fitted) == 2


def test_garch_beats_the_historical_mean_on_garch_data() -> None:
    data = VarianceData.from_returns(simulate(7, 3000, 2e-6, 0.10, 0.0, 0.88))
    splits = folds(3000, 1000, 500)
    losses = []
    for forecaster in (Garch(kind="garch"), HistoricalMean()):
        result = out_of_sample(forecaster, data, splits)
        assert isinstance(result, OutOfSample)
        loss = qlike(result.realized, result.forecast)
        assert not isinstance(loss, NotComputable)
        losses.append(loss)
    test = diebold_mariano(losses[0], losses[1], DieboldMarianoConfig())
    assert isinstance(test, DieboldMarianoResult)
    assert test.statistic < 0.0
    assert test.p_a_better < 0.01


def test_too_little_history_is_not_computable() -> None:
    data = VarianceData(returns=np.zeros(12), realized=np.ones(12))
    result = out_of_sample(RollingVariance(window=5), data, folds(12, 4, 3))
    assert isinstance(result, NotComputable)
    assert result.reason.startswith("fold 0: too little history")


@pytest.mark.parametrize(
    "splits",
    [
        (),
        (Split(train=np.array([0, 2]), test=np.array([3])),),
        (Split(train=np.array([0, 1]), test=np.array([3, 5])),),
        (Split(train=np.array([4, 5]), test=np.array([2, 3])),),
        (Split(train=np.array([0, 1]), test=np.array([9, 10])),),
        (Split(train=np.array([0, 1]), test=np.array([], dtype=np.int64)),),
    ],
)
def test_bad_splits_are_refused(splits: tuple[Split, ...]) -> None:
    data = VarianceData(returns=np.zeros(10), realized=np.ones(10))
    with pytest.raises(ConfigError):
        out_of_sample(LastValue(), data, splits)


# Inputs


@pytest.mark.parametrize(
    ("returns", "realized"),
    [
        (np.zeros((2, 2)), np.zeros(4)),
        (np.zeros(3), np.zeros(4)),
        (np.array([0.0, np.nan]), np.zeros(2)),
        (np.zeros(2), np.array([1.0, -1.0])),
    ],
)
def test_bad_data_is_refused(returns: np.ndarray, realized: np.ndarray) -> None:
    with pytest.raises(DataError):
        VarianceData(returns=returns, realized=realized)


def test_bad_configs_are_rejected() -> None:
    with pytest.raises(ValidationError):
        RollingVariance(window=0)
    with pytest.raises(ValidationError):
        Garch.model_validate({"kind": "egarch"})
