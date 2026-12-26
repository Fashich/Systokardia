"""Tests for stationary bootstrap confidence intervals (P1-11, FR-V5).

Every series here is synthetic test data drawn from seeded streams.

Coverage tolerances were measured once with this module before the tests were written:

- iid normal, n = 200, mean, default block length n ** (1/3), 95% percentile interval: coverage
  0.941 over 1000 series (binomial se 0.007). With block length 1 (the ordinary bootstrap) it
  was 0.948 to 0.954, so the percentile mechanics are right.
- AR(1) with phi 0.5, n = 200, mean, default block length: coverage 0.895 over 20 x 200 series
  (sd 0.018 between groups of 200). The stationary bootstrap understates the variance of the
  mean at this sample size: the bootstrap variance was 0.73 of the true variance for block
  lengths 5.85, 10 and 20. For iid data the ratio is about 1 - 2L/n (0.97, 0.90 and 0.81 at
  those lengths), the known downward bias of block bootstraps from centring at the sample mean.
  Low coverage on dependent data at n = 200 is therefore expected, not a defect.

The coverage tests use 200 series each (binomial sd about 0.016 near 0.93, 0.022 near 0.89) and
check a band of about 3 sd around the measured value.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from systokardia.core import ConfigError, DataError
from systokardia.core.rng import RunRng
from systokardia.validation import (
    BootstrapConfig,
    BootstrapInterval,
    NotComputable,
    stationary_bootstrap,
    stationary_indices,
)

N_SERIES = 200
N = 200


def ar1(rng: np.random.Generator, n: int, phi: float, mu: float) -> np.ndarray:
    """A stationary AR(1) series with unit innovation variance, shifted by ``mu`` (test data)."""
    e = rng.standard_normal(n)
    x = np.empty(n)
    x[0] = e[0] / np.sqrt(1.0 - phi**2)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + e[t]
    return x + mu


def interval(values: np.ndarray, config: BootstrapConfig, seed: int) -> BootstrapInterval:
    result = stationary_bootstrap(values, config, RunRng(seed))
    assert isinstance(result, BootstrapInterval)
    return result


def coverage(kind: str, config: BootstrapConfig) -> float:
    data = RunRng(2026).generator(f"test-data-{kind}")
    hits = 0
    for r in range(N_SERIES):
        x = data.standard_normal(N) + 0.1 if kind == "iid" else ar1(data, N, 0.5, 0.1)
        result = interval(x, config, seed=r)
        hits += result.lower <= 0.1 <= result.upper
    return hits / N_SERIES


# Resampling indices


def test_indices_have_the_right_shape_and_range() -> None:
    idx = stationary_indices(50, 4.0, 30, np.random.default_rng(1))
    assert idx.shape == (30, 50)
    assert idx.min() >= 0
    assert idx.max() <= 49


@settings(max_examples=40, deadline=None)
@given(st.integers(1, 60), st.floats(1.0, 60.0), st.integers(0, 2**32))
def test_indices_stay_in_range(n: int, length: float, seed: int) -> None:
    idx = stationary_indices(n, min(length, float(n)), 5, np.random.default_rng(seed))
    assert idx.shape == (5, n)
    assert ((idx >= 0) & (idx < n)).all()


def test_blocks_wrap_around_the_end() -> None:
    # With mean block length n most steps continue a block, and a block that reaches the last
    # index continues at index 0.
    idx = stationary_indices(5, 5.0, 400, np.random.default_rng(2))
    after_last = idx[:, 1:][idx[:, :-1] == 4]
    assert (after_last == 0).mean() > 0.7


def test_block_starts_occur_at_rate_one_over_length() -> None:
    idx = stationary_indices(1000, 5.0, 200, np.random.default_rng(3))
    continued = (np.diff(idx, axis=1) % 1000) == 1
    # A new block can also continue by chance with probability 1/n; that is negligible here.
    assert abs((1.0 - continued.mean()) - 0.2) < 0.005
    counts = np.bincount(idx.ravel(), minlength=1000)
    assert counts.min() > 120
    assert counts.max() < 290


def test_block_length_one_draws_every_index_independently() -> None:
    idx = stationary_indices(400, 1.0, 50, np.random.default_rng(4))
    continued = (np.diff(idx, axis=1) % 400) == 1
    assert continued.mean() < 0.01


def test_indices_are_chunked_without_changing_the_count(monkeypatch: pytest.MonkeyPatch) -> None:
    import systokardia.validation.bootstrap as module

    monkeypatch.setattr(module, "CHUNK_CELLS", 100)
    idx = stationary_indices(30, 3.0, 17, np.random.default_rng(5))
    assert idx.shape == (17, 30)


@pytest.mark.parametrize(("n", "length"), [(0, 1.0), (10, 0.5), (10, 11.0)])
def test_bad_index_arguments_are_refused(n: int, length: float) -> None:
    with pytest.raises(ConfigError):
        stationary_indices(n, length, 10, np.random.default_rng(0))


# Intervals


def test_interval_is_deterministic_and_records_its_inputs() -> None:
    x = RunRng(1).generator("test-data").standard_normal(100)
    config = BootstrapConfig(statistic="mean", n_resamples=500)
    one = interval(x, config, seed=7)
    two = interval(x, config, seed=7)
    other = interval(x, config, seed=8)
    assert one.digest() == two.digest()
    assert (one.lower, one.upper) != (other.lower, other.upper)
    assert one.estimate == pytest.approx(float(x.mean()))
    assert one.lower < one.estimate < one.upper
    assert one.mean_block_length == pytest.approx(100 ** (1 / 3))
    assert one.block_length_rule == "cube_root"
    data = json.loads(one.canonical_json())
    assert data["version"] == 1
    assert data["seed"] == 7
    assert data["stream"] == "validation.bootstrap"


def test_streams_are_independent() -> None:
    x = RunRng(1).generator("test-data").standard_normal(100)
    config = BootstrapConfig(statistic="mean", n_resamples=500)
    a = stationary_bootstrap(x, config, RunRng(7), stream="a")
    b = stationary_bootstrap(x, config, RunRng(7), stream="b")
    assert isinstance(a, BootstrapInterval)
    assert isinstance(b, BootstrapInterval)
    assert (a.lower, a.upper) != (b.lower, b.upper)


def test_given_block_length_is_used() -> None:
    x = RunRng(1).generator("test-data").standard_normal(100)
    config = BootstrapConfig(statistic="sd", n_resamples=500, mean_block_length=4.0)
    result = interval(x, config, seed=1)
    assert result.mean_block_length == 4.0
    assert result.block_length_rule == "given"
    assert result.estimate == pytest.approx(float(x.std(ddof=1)))


def test_sharpe_is_per_observation() -> None:
    x = RunRng(1).generator("test-data").standard_normal(100) + 0.3
    result = interval(x, BootstrapConfig(statistic="sharpe", n_resamples=500), seed=1)
    assert result.estimate == pytest.approx(float(x.mean() / x.std(ddof=1)))


def test_wider_confidence_gives_a_wider_interval() -> None:
    x = RunRng(1).generator("test-data").standard_normal(150)
    narrow = interval(x, BootstrapConfig(statistic="mean", confidence=0.8), seed=3)
    wide = interval(x, BootstrapConfig(statistic="mean", confidence=0.99), seed=3)
    assert wide.lower < narrow.lower
    assert wide.upper > narrow.upper


# Not computable and refusals


def test_too_few_observations_is_not_computable() -> None:
    result = stationary_bootstrap(np.arange(19.0), BootstrapConfig(statistic="mean"), RunRng(1))
    assert result == NotComputable(reason="19 observations, fewer than min_observations (20)")


def test_constant_series_is_not_computable() -> None:
    for statistic in ("mean", "sd", "sharpe"):
        config = BootstrapConfig(statistic=statistic)
        result = stationary_bootstrap(np.full(50, 0.25), config, RunRng(1))
        assert result == NotComputable(reason="the series is constant")


def test_sharpe_without_a_value_on_some_resamples_is_not_computable() -> None:
    # One non-zero value in 20: many resamples miss it and are constant.
    x = np.zeros(20)
    x[3] = 1.0
    result = stationary_bootstrap(x, BootstrapConfig(statistic="sharpe"), RunRng(1))
    assert isinstance(result, NotComputable)
    assert result.reason.startswith("sharpe has no value on ")


@pytest.mark.parametrize("values", [np.zeros((5, 5)), np.array([0.0, np.nan] * 20)])
def test_bad_values_are_refused(values: np.ndarray) -> None:
    with pytest.raises(DataError):
        stationary_bootstrap(values, BootstrapConfig(statistic="mean"), RunRng(1))


def test_block_length_longer_than_the_series_is_refused() -> None:
    config = BootstrapConfig(statistic="mean", mean_block_length=50.0)
    with pytest.raises(ConfigError, match="mean_block_length"):
        stationary_bootstrap(np.arange(30.0), config, RunRng(1))


@pytest.mark.parametrize(
    "fields",
    [
        {"statistic": "median"},
        {"statistic": "mean", "confidence": 0.5},
        {"statistic": "mean", "confidence": 1.0},
        {"statistic": "mean", "n_resamples": 99},
        {"statistic": "mean", "mean_block_length": 0.5},
        {"statistic": "mean", "mean_block_length": float("inf")},
        {"statistic": "mean", "min_observations": 2},
        {"statistic": "mean", "other": 1},
    ],
)
def test_bad_configs_are_rejected(fields: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        BootstrapConfig.model_validate(fields)


# Coverage on synthetic data with a known mean (see the module docstring for the tolerances)


def test_coverage_on_iid_data() -> None:
    cov = coverage("iid", BootstrapConfig(statistic="mean", n_resamples=1000))
    assert 0.89 <= cov <= 0.99


def test_coverage_on_ar1_data() -> None:
    cov = coverage("ar1", BootstrapConfig(statistic="mean", n_resamples=1000))
    assert 0.83 <= cov <= 0.96


def test_variance_of_the_mean_matches_the_exact_formula() -> None:
    # Politis and Romano (1994): given the data, the variance of the resampled mean is a weighted
    # sum of circular autocovariances with weights (1 - k / n) * (1 - 1 / L) ** k.
    n, length, n_resamples = 100, 5.0, 40_000
    x = ar1(RunRng(2026).generator("test-data-exact"), n, 0.5, 0.0)
    d = x - x.mean()
    cov = np.array([np.mean(d * np.roll(d, -k)) for k in range(n)])
    k = np.arange(1, n)
    exact = (cov[0] + 2 * np.sum((1 - k / n) * (1 - 1 / length) ** k * cov[1:])) / n
    indices = stationary_indices(n, length, n_resamples, RunRng(2026).generator("test-exact"))
    simulated = x[indices].mean(axis=1).var()
    # The relative sd of a variance from 40000 near-normal means is sqrt(2 / 40000) = 0.7%.
    assert simulated == pytest.approx(exact, rel=0.03)


def test_blocks_matter_on_dependent_data() -> None:
    # Ignoring the dependence (block length 1) understates the variance about threefold for
    # phi 0.5, so coverage drops far below what the block bootstrap gives.
    blocks = coverage("ar1", BootstrapConfig(statistic="mean", n_resamples=1000))
    single = coverage(
        "ar1", BootstrapConfig(statistic="mean", n_resamples=1000, mean_block_length=1.0)
    )
    assert single < 0.8
    assert blocks - single > 0.1
