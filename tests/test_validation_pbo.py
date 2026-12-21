"""Tests for the probability of backtest overfitting (P1-13, FR-V4).

Every return matrix here is synthetic test data, hand-written or drawn from seeded streams.

Rates measured once with this module before the tests were written (20 seeds, T = 1000,
N = 20 iid normal trials):
- no edge: mean PBO 0.469 (S = 8) and 0.464 (S = 16), with a seed-to-seed sd of about 0.2 and a
  range of 0.13 to 0.86. Combinations share data, so one matrix gives a noisy PBO; the mean
  over seeds is close to the 0.5 expected when the in-sample winner's out-of-sample rank is
  uniform;
- one trial with a drift of 0.3 sd per observation: PBO 0 (S = 8) and at most 0.00008 (S = 16).
"""

from __future__ import annotations

import json
import math
from math import comb

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from systokardia.core import DataError
from systokardia.core.rng import RunRng
from systokardia.validation import MAX_BLOCKS, NotComputable, PboConfig, PboReport, pbo


def report(x: np.ndarray, **config: object) -> PboReport:
    result = pbo(x, PboConfig.model_validate(config))
    assert isinstance(result, PboReport)
    return result


def noise(seed: int, t: int = 400, n: int = 10) -> np.ndarray:
    return RunRng(seed).generator("test-data-pbo").standard_normal((t, n)) * 0.01


# Hand-worked cases with S = 2: two combinations, first half in sample then second half.


def test_reversal_is_fully_overfit() -> None:
    # Trial 0 wins the first half and loses the second; trial 1 the reverse; trial 2 is flat-ish.
    x = np.array(
        [
            [3.0, -1.0, 0.1],
            [2.0, -2.0, -0.1],
            [-1.0, 3.0, 0.1],
            [-2.0, 2.0, -0.1],
        ]
    )
    result = report(x, n_blocks=2, metric="mean")
    # Each in-sample winner ranks last out of sample: w = 1/4, logit ln(1/3).
    assert result.logits == pytest.approx((math.log(1 / 3), math.log(1 / 3)))
    assert result.pbo == 1.0
    assert result.n_combinations == 2
    assert result.degradation.in_sample == (2.5, 2.5)
    assert result.degradation.out_of_sample == (-1.5, -1.5)
    assert result.degradation.prob_oos_loss == 1.0
    assert result.degradation.slope is None


def test_dominant_trial_is_not_overfit() -> None:
    x = np.array([[2.0, 0.0, 1.0], [3.0, 1.0, 0.0], [2.0, 0.0, 1.0], [3.0, 1.0, 0.0]])
    result = report(x, n_blocks=2, metric="mean")
    # Trial 0 wins both halves and ranks first of 3: w = 3/4, logit ln 3.
    assert result.logits == pytest.approx((math.log(3), math.log(3)))
    assert result.pbo == 0.0


def test_in_sample_ties_average_their_ranks() -> None:
    # Trials 0 and 1 tie in sample in the first combination; out of sample they rank 3 and 1.
    x = np.array([[1.0, 1.0, 0.0], [1.0, 1.0, 0.0], [2.0, -1.0, 0.0], [2.0, -1.0, 0.0]])
    result = report(x, n_blocks=2, metric="mean")
    # First: w = (3/4 + 1/4) / 2 = 1/2, logit 0. Second: trial 0 wins and ties trial 1 out of
    # sample, average rank 2.5: w = 5/8, logit ln(5/3).
    assert result.logits == pytest.approx((0.0, math.log(5 / 3)))
    assert result.pbo == 0.5


def test_identical_trials_give_pbo_one() -> None:
    column = noise(1, n=1)
    result = report(np.repeat(column, 6, axis=1), n_blocks=8)
    assert set(result.logits) == {0.0}
    assert result.pbo == 1.0


@settings(max_examples=25, deadline=None)
@given(st.integers(0, 2**32 - 1), st.permutations(range(6)))
def test_result_does_not_depend_on_trial_order(seed: int, order: list[int]) -> None:
    x = RunRng(seed).generator("test-data").standard_normal((40, 6))
    x[:, 2] = x[:, 4]  # a duplicated trial makes ties
    assert report(x[:, order], n_blocks=4).digest() == report(x, n_blocks=4).digest()


# Synthetic data (rates in the module docstring)


def test_noise_gives_about_one_half_on_average() -> None:
    values = [report(noise(seed, t=1000, n=20), n_blocks=8).pbo for seed in range(20)]
    # Mean of 20 seeds: sd about 0.2 / sqrt(20) = 0.045; the band is about 3 sd around 0.5.
    assert 0.35 <= float(np.mean(values)) <= 0.65


def test_planted_edge_is_not_overfit() -> None:
    x = noise(4, t=1000, n=20)
    x[:, 7] += 0.003
    result = report(x, n_blocks=8)
    assert result.pbo == 0.0
    assert min(result.logits) > 0.0
    assert result.degradation.prob_oos_loss == 0.0


def test_full_size_run_reports_the_cap() -> None:
    result = report(noise(5, t=200, n=4))
    assert result.config.n_blocks == MAX_BLOCKS == 16
    assert result.n_combinations == comb(16, 8) == len(result.logits)
    assert result.max_blocks == 16
    data = json.loads(result.canonical_json())
    assert data["version"] == 1
    assert data["n_combinations"] == 12870


def test_degradation_fit_is_reported() -> None:
    result = report(noise(6), n_blocks=6)
    fit = np.polyfit(result.degradation.in_sample, result.degradation.out_of_sample, 1)
    assert result.degradation.slope == pytest.approx(fit[0])
    assert result.degradation.intercept == pytest.approx(fit[1])


# Not computable and refusals


def test_one_trial_is_not_computable() -> None:
    assert pbo(noise(1, n=1), PboConfig()) == NotComputable(reason="1 trial, at least 2 are needed")


def test_too_few_observations_is_not_computable() -> None:
    result = pbo(noise(1, t=31), PboConfig())
    assert result == NotComputable(reason="31 observations, fewer than 2 * n_blocks (32)")


def test_constant_trial_has_no_sharpe() -> None:
    x = noise(2)
    x[:, 0] = 0.0
    result = pbo(x, PboConfig(n_blocks=4))
    assert isinstance(result, NotComputable)
    assert "constant" in result.reason
    assert isinstance(pbo(x, PboConfig(n_blocks=4, metric="mean")), PboReport)


@pytest.mark.parametrize("values", [np.zeros(40), np.full((40, 3), np.nan)])
def test_bad_values_are_refused(values: np.ndarray) -> None:
    with pytest.raises(DataError):
        pbo(values, PboConfig(n_blocks=4))


@pytest.mark.parametrize(
    "fields",
    [{"n_blocks": 3}, {"n_blocks": 0}, {"n_blocks": 18}, {"metric": "sortino"}, {"other": 1}],
)
def test_bad_configs_are_rejected(fields: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        PboConfig.model_validate(fields)
