"""Tests for the minimum track record and backtest lengths (P1-15, FR-V7).

The moments are hand-written and the simulated returns come from seeded streams.
"""

from __future__ import annotations

import json
import math
from statistics import NormalDist

import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from systokardia.core import ConfigError
from systokardia.core.rng import RunRng
from systokardia.validation import (
    BacktestLengthConfig,
    MinBacktestLength,
    MinTrackRecord,
    NotComputable,
    ReturnMoments,
    TrackRecordConfig,
    min_backtest_length,
    min_track_record_length,
    probabilistic_sharpe,
)

DAILY = 1.0 / math.sqrt(250)  # an annualized Sharpe ratio of 1 at 250 observations per year


def moments(sharpe: float, skew: float = 0.0, kurt: float = 3.0, n: int = 1000) -> ReturnMoments:
    return ReturnMoments(n_observations=n, sharpe=sharpe, skewness=skew, kurtosis=kurt)


def track(m: ReturnMoments, **config: object) -> MinTrackRecord:
    result = min_track_record_length(m, TrackRecordConfig.model_validate(config))
    assert isinstance(result, MinTrackRecord)
    return result


def backtest(n_trials: int, target: float, periods: int | None = None) -> MinBacktestLength:
    config = BacktestLengthConfig(target_sharpe=target, periods_per_year=periods)
    result = min_backtest_length(n_trials, config)
    assert isinstance(result, MinBacktestLength)
    return result


# Minimum track record length


def test_track_record_by_hand() -> None:
    # SR 0.1, normal: term 1 + 0.5 * 0.01 = 1.005; z(0.95) = 1.644854;
    # 1 + 1.005 * (16.44854)^2 = 1 + 1.005 * 270.5543 = 272.907.
    result = track(moments(0.1, n=272))
    assert result.exact_length == pytest.approx(272.907, abs=1e-3)
    assert result.min_observations == 273
    assert result.sufficient is False
    assert track(moments(0.1, n=273)).sufficient is True


def test_skew_and_kurtosis_lengthen_the_track_record() -> None:
    # g3 -2, g4 9: term 1 + 0.2 + 2 * 0.01 = 1.22; 1 + 1.22 * 270.5543 = 331.076.
    result = track(moments(0.1, skew=-2.0, kurt=9.0))
    assert result.exact_length == pytest.approx(331.076, abs=1e-3)


@settings(max_examples=100, deadline=None)
@given(
    sharpe=st.floats(0.02, 0.5),
    benchmark=st.floats(-0.1, 0.4),
    skew=st.floats(-2.0, 1.0),
    confidence=st.floats(0.6, 0.99),
)
def test_length_is_where_the_psr_reaches_the_confidence(
    sharpe: float, benchmark: float, skew: float, confidence: float
) -> None:
    assume(sharpe - benchmark > 0.01)
    m = moments(sharpe, skew=skew, kurt=skew**2 + 4.0)
    needed = track(m, benchmark=benchmark, confidence=confidence).min_observations
    at = probabilistic_sharpe(sharpe, benchmark, needed, m.skewness, m.kurtosis)
    assert isinstance(at, float)
    assert at >= confidence - 1e-9
    if needed > 2:
        before = probabilistic_sharpe(sharpe, benchmark, needed - 1, m.skewness, m.kurtosis)
        assert isinstance(before, float)
        assert before < confidence + 1e-9


def test_track_record_grows_with_confidence_and_benchmark() -> None:
    m = moments(0.1)
    by_confidence = [track(m, confidence=c).exact_length for c in (0.6, 0.9, 0.95, 0.99)]
    by_benchmark = [track(m, benchmark=b).exact_length for b in (-0.05, 0.0, 0.05, 0.09)]
    assert by_confidence == sorted(by_confidence)
    assert by_benchmark == sorted(by_benchmark)


@pytest.mark.parametrize("sharpe", [0.05, 0.02, -0.1])
def test_no_length_is_enough_at_or_below_the_benchmark(sharpe: float) -> None:
    result = min_track_record_length(moments(sharpe), TrackRecordConfig(benchmark=0.05))
    assert isinstance(result, NotComputable)
    assert "no length is enough" in result.reason


def test_non_positive_variance_term_is_not_computable() -> None:
    result = min_track_record_length(moments(1.0, skew=2.0, kurt=1.0), TrackRecordConfig())
    assert isinstance(result, NotComputable)
    assert "not positive" in result.reason


# Minimum backtest length


def test_two_trials_by_hand() -> None:
    # For N = 2 only gamma * Phi^-1(1 - 1/(2e)) is left, because Phi^-1(1/2) = 0.
    z = 0.5772156649015329 * NormalDist().inv_cdf(1.0 - 1.0 / (2.0 * math.e))
    assert backtest(2, 0.1).exact_length == pytest.approx((z / 0.1) ** 2, rel=1e-12)


def test_years_and_observations_agree() -> None:
    # Annualized target 1: five years of daily data are enough for 45 trials, not for 46.
    enough = backtest(45, DAILY, periods=250)
    assert enough.years == pytest.approx(4.998, abs=1e-3)
    assert enough.min_observations == 1250
    assert backtest(46, DAILY, periods=250).years == pytest.approx(5.036, abs=1e-3)
    # The formula gives years directly when the target is annualized.
    assert backtest(45, 1.0).exact_length == pytest.approx(enough.years, rel=1e-12)
    assert backtest(45, DAILY).years is None


@settings(max_examples=100, deadline=None)
@given(n=st.integers(2, 5000), target=st.floats(0.01, 2.0))
def test_backtest_length_is_monotone_and_bounded(n: int, target: float) -> None:
    length = backtest(n, target).exact_length
    assert backtest(n + 1, target).exact_length > length
    assert backtest(n, target * 1.1).exact_length < length
    assert length < 2.0 * math.log(n) / target**2  # E[max of N normals] <= sqrt(2 ln N)


def test_luck_reaches_the_target_at_the_minimum_length() -> None:
    # 20 trials of no skill, 1000 repetitions: at the minimum length the mean best Sharpe ratio
    # is the target; at four times that length it is half the target. The sd of one maximum is
    # about 0.5 / sqrt(n), so the mean has a relative error of about 1%; the rest of the 5% band
    # is for the approximations behind the formula.
    target = 0.2
    n = backtest(20, target).min_observations
    data = RunRng(2026).generator("test-data-min-length")
    for factor, expected in ((1, target), (4, target / 2)):
        x = data.standard_normal((1000, 20, factor * n))
        best = (x.mean(axis=2) / x.std(axis=2, ddof=1)).max(axis=1)
        assert float(best.mean()) == pytest.approx(expected, rel=0.05)


def test_one_trial_is_not_computable_and_zero_is_refused() -> None:
    config = BacktestLengthConfig(target_sharpe=0.1)
    assert isinstance(min_backtest_length(1, config), NotComputable)
    with pytest.raises(ConfigError):
        min_backtest_length(0, config)


# Reports and configs


def test_reports_are_versioned_and_deterministic() -> None:
    record = track(moments(0.1), periods_per_year=250)
    assert record.years == pytest.approx(record.exact_length / 250)
    assert record.digest() == track(moments(0.1), periods_per_year=250).digest()
    data = json.loads(backtest(10, 0.1).canonical_json())
    assert data["version"] == 1
    assert data["n_trials"] == 10


@pytest.mark.parametrize(
    "fields",
    [{"confidence": 0.5}, {"confidence": 1.0}, {"benchmark": float("nan")}, {"other": 1}],
)
def test_bad_track_record_configs_are_rejected(fields: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        TrackRecordConfig.model_validate(fields)


@pytest.mark.parametrize(
    "fields",
    [{}, {"target_sharpe": 0.0}, {"target_sharpe": 0.1, "periods_per_year": 0}],
)
def test_bad_backtest_configs_are_rejected(fields: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        BacktestLengthConfig.model_validate(fields)
