"""Tests for the deflated Sharpe ratio (P1-12, FR-V3).

Every return series here is synthetic test data drawn from seeded streams.

Paper example (Bailey and Lopez de Prado, 2014, "A numerical example"): annualized Sharpe ratio
2.5 over 5 years of daily data (T = 1250, 250 observations per year). The symbols of the example
inputs did not survive text extraction of the paper; the inputs used below (N = 100 trials,
variance of annualized Sharpe ratios 1/2, skewness -3, kurtosis 10) are the ones that reproduce
every number that did: "only a 90% chance" at N = 100, 0.9505 at N = 46, and for normal returns
the 95% level reached at N = 88.

Zero-edge rates were measured once with this module before the tests were written (5 seeds):
- best of 20 zero-edge trials, T = 250: DSR above 0.95 in 0.0 to 0.5% of 200 cases, while the
  PSR against zero passed 60 to 66% of the time;
- a single zero-edge trial (N = 1, so DSR is the PSR against zero): 4.0 to 5.5% of 1000 cases.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from conftest import MakeRegistration
from systokardia.core import ConfigError, DataError, LedgerError
from systokardia.core.rng import RunRng
from systokardia.ledger import Ledger, RunInput
from systokardia.validation import (
    DeflatedSharpe,
    DsrConfig,
    NotComputable,
    ReturnMoments,
    TrialCounts,
    deflated_sharpe,
    deflated_sharpe_for_run,
    expected_max_sharpe,
    ledger_trials,
    probabilistic_sharpe,
    return_moments,
)

DAY = datetime(2026, 12, 21, 12, 0, 0, tzinfo=UTC)
GRID_CONFIG = {"window": 256, "variant": "log-interval"}
PAPER_SHARPE = 2.5 / math.sqrt(250)
PAPER_VARIANCE = 0.5 / 250


def paper_dsr(n_trials: int, skewness: float, kurtosis: float) -> float:
    benchmark = expected_max_sharpe(n_trials, PAPER_VARIANCE)
    result = probabilistic_sharpe(PAPER_SHARPE, benchmark, 1250, skewness, kurtosis)
    assert isinstance(result, float)
    return result


def one_trial() -> TrialCounts:
    return TrialCounts(n_trials=1, n_statistics=1, sharpe_variance=None)


def series(seed: int, n: int = 250, mean: float = 0.0) -> np.ndarray:
    return RunRng(seed).generator("test-data").standard_normal(n) * 0.01 + mean


def result_of(returns: np.ndarray, trials: TrialCounts, **config: Any) -> DeflatedSharpe:
    result = deflated_sharpe(returns, trials, DsrConfig(**config))
    assert isinstance(result, DeflatedSharpe)
    return result


# Formulas


def test_paper_example_is_reproduced() -> None:
    assert expected_max_sharpe(100, PAPER_VARIANCE) == pytest.approx(0.1132, abs=5e-5)
    assert paper_dsr(100, -3.0, 10.0) == pytest.approx(0.9004, abs=5e-5)
    assert paper_dsr(46, -3.0, 10.0) == pytest.approx(0.9505, abs=5e-5)
    assert paper_dsr(88, 0.0, 3.0) == pytest.approx(0.9505, abs=5e-5)
    assert paper_dsr(87, 0.0, 3.0) > 0.95 > paper_dsr(89, 0.0, 3.0)


def test_one_trial_has_a_zero_benchmark() -> None:
    assert expected_max_sharpe(1, 0.3) == 0.0
    x = series(1, mean=0.001)
    result = result_of(x, one_trial())
    assert result.benchmark == 0.0
    assert result.dsr == result.psr_zero


def test_expected_maximum_for_two_trials() -> None:
    # With N = 2, Phi^-1(1/2) = 0 leaves sqrt(V) * gamma * Phi^-1(1 - 1/(2e)).
    z = NormalDist().inv_cdf(1.0 - 1.0 / (2.0 * math.e))
    assert expected_max_sharpe(2, 4.0) == pytest.approx(2.0 * 0.5772156649015329 * z, rel=1e-12)


@settings(max_examples=50, deadline=None)
@given(st.integers(1, 5000), st.floats(1e-6, 10.0))
def test_benchmark_grows_with_the_number_of_trials(n: int, variance: float) -> None:
    assert expected_max_sharpe(n + 1, variance) > expected_max_sharpe(n, variance)


def test_dsr_decreases_as_trials_grow() -> None:
    x = series(2, n=500, mean=0.002)
    values = [
        result_of(x, TrialCounts(n_trials=n, n_statistics=n, sharpe_variance=0.004)).dsr
        for n in (1, 2, 5, 20, 100, 1000)
    ]
    assert values == sorted(values, reverse=True)
    assert len(set(values)) == len(values)


def test_psr_of_a_normal_series_at_its_own_sharpe_is_one_half() -> None:
    assert probabilistic_sharpe(0.1, 0.1, 100, 0.0, 3.0) == pytest.approx(0.5)


@pytest.mark.parametrize(("n", "variance"), [(0, 1.0), (5, -1.0), (5, float("nan"))])
def test_bad_benchmark_arguments_are_refused(n: int, variance: float) -> None:
    with pytest.raises(ConfigError):
        expected_max_sharpe(n, variance)


def test_too_short_for_psr_is_refused() -> None:
    with pytest.raises(ConfigError):
        probabilistic_sharpe(0.1, 0.0, 1, 0.0, 3.0)


def test_non_positive_variance_term_is_not_computable() -> None:
    result = probabilistic_sharpe(1.0, 0.0, 100, 2.0, 1.0)
    assert isinstance(result, NotComputable)
    assert "not positive" in result.reason


# Moments


def test_moments_of_a_hand_checked_series() -> None:
    # Values 0, 0, 0, 4: mean 1, central moments m2 3, m3 6, m4 21, sd (ddof 1) 2.
    moments = return_moments([0.0, 0.0, 0.0, 4.0])
    assert moments == ReturnMoments(
        n_observations=4, sharpe=0.5, skewness=6 / 3**1.5, kurtosis=21 / 9
    )


def test_moments_refuse_bad_input() -> None:
    with pytest.raises(DataError):
        return_moments(np.zeros((3, 3)))
    with pytest.raises(DataError):
        return_moments([0.1, np.inf])
    assert isinstance(return_moments([1.0]), NotComputable)
    assert return_moments([0.2] * 30) == NotComputable(reason="the series is constant")


# Results


def test_result_is_deterministic_and_annualized_only_for_reading() -> None:
    x = series(3, mean=0.001)
    trials = TrialCounts(n_trials=10, n_statistics=10, sharpe_variance=0.003)
    plain = result_of(x, trials)
    yearly = result_of(x, trials, periods_per_year=250)
    assert plain.digest() == result_of(x, trials).digest()
    assert plain.sharpe_annualized is None
    assert yearly.dsr == plain.dsr
    assert yearly.sharpe_annualized == pytest.approx(plain.sharpe * math.sqrt(250))
    assert yearly.benchmark_annualized == pytest.approx(plain.benchmark * math.sqrt(250))
    data = json.loads(plain.canonical_json())
    assert data["version"] == 1
    assert data["trials"]["n_trials"] == 10


def test_not_computable_cases() -> None:
    short = deflated_sharpe(series(4, n=19), one_trial(), DsrConfig())
    assert short == NotComputable(reason="19 observations, fewer than min_observations (20)")
    flat = deflated_sharpe(np.full(50, 0.01), one_trial(), DsrConfig())
    assert flat == NotComputable(reason="the series is constant")
    no_variance = TrialCounts(n_trials=5, n_statistics=1, sharpe_variance=None)
    missing = deflated_sharpe(series(4), no_variance, DsrConfig())
    assert isinstance(missing, NotComputable)
    assert "at least 2" in missing.reason


def test_a_non_positive_variance_term_is_not_computable(monkeypatch: pytest.MonkeyPatch) -> None:
    # Sample moments keep the term at or above (1 - g3 * SR / 2) ** 2, so it is forced here.
    import systokardia.validation.dsr as module

    forced = ReturnMoments(n_observations=100, sharpe=1.0, skewness=2.0, kurtosis=1.0)
    monkeypatch.setattr(module, "return_moments", lambda _: forced)
    result = deflated_sharpe(series(6), one_trial(), DsrConfig())
    assert isinstance(result, NotComputable)
    assert "not positive" in result.reason


@pytest.mark.parametrize(
    "fields",
    [{"min_observations": 2}, {"periods_per_year": 0}, {"other": 1}],
)
def test_bad_configs_are_rejected(fields: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        DsrConfig.model_validate(fields)


# Zero-edge strategies (rates measured in the module docstring)


def test_best_of_many_zero_edge_trials_is_deflated() -> None:
    data = RunRng(2026).generator("test-data-zero-edge")
    dsr_pass = psr_pass = 0
    for _ in range(200):
        x = data.standard_normal((20, 250)) * 0.01
        sharpe = x.mean(axis=1) / x.std(axis=1, ddof=1)
        trials = TrialCounts(
            n_trials=20, n_statistics=20, sharpe_variance=float(sharpe.var(ddof=1))
        )
        result = result_of(x[sharpe.argmax()], trials)
        dsr_pass += result.dsr > 0.95
        psr_pass += result.psr_zero > 0.95
    # The selected best looks significant most of the time without deflation; with it, the pass
    # rate stays below the nominal 5% (binomial sd about 1.5% at 5% and 200 cases).
    assert psr_pass / 200 > 0.5
    assert dsr_pass / 200 <= 0.05


def test_single_zero_edge_trial_passes_at_about_the_nominal_rate() -> None:
    x = RunRng(2026).generator("test-data-one").standard_normal((1000, 250)) * 0.01
    rate = np.mean([result_of(row, one_trial()).dsr > 0.95 for row in x])
    # Binomial sd at 5% and 1000 cases is about 0.7%; the band is about 3 sd.
    assert 0.03 <= rate <= 0.075


# Trials read from the ledger


def trial(family: str, window: int, statistic: float | None, **overrides: Any) -> RunInput:
    values: dict[str, Any] = {
        "kind": "test-strategy",
        "run_kind": "exploration",
        "config": {"window": window},
        "seed": 7,
        "data_hash": "c" * 64,
        "family": family,
        "statistic": statistic,
        "result": {"ok": True},
    }
    values.update(overrides)
    return RunInput(**values)


@pytest.fixture
def ledger(tmp_path: Path) -> Iterator[Ledger]:
    with Ledger(tmp_path / "ledger.sqlite3") as handle:
        yield handle


def test_ledger_trials_count_the_family_at_the_time_of_the_run(
    ledger: Ledger, make_registration: MakeRegistration
) -> None:
    registration = ledger.register(make_registration(), now=DAY)
    family = registration.family
    first = ledger.append(trial(family, 1, 0.01), now=DAY, code_version="v")
    ledger.append(trial(family, 1, 0.01), now=DAY, code_version="v")  # repeat, not a trial
    ledger.append(trial("other", 2, 0.5), now=DAY, code_version="v")
    ledger.append(trial(family, 2, None, run_kind="selftest"), now=DAY, code_version="v")
    ledger.append(trial(family, 3, None), now=DAY, code_version="v")
    third = ledger.append(
        trial(
            family,
            0,
            0.04,
            run_kind="confirmatory",
            config=GRID_CONFIG,
            data_hash="e" * 64,
            registration_id=registration.registration_id,
            segment="evaluation",
            manifest_hash="ab" * 32,
        ),
        now=DAY,
        code_version="v",
    )
    ledger.append(trial(family, 4, 0.07), now=DAY, code_version="v")  # after the evaluated run

    at_first = ledger_trials(ledger, first.run_id)
    assert at_first == TrialCounts(
        family=family,
        run_id=first.run_id,
        n_trials=1,
        n_confirmatory=0,
        n_statistics=1,
        sharpe_variance=None,
    )
    at_third = ledger_trials(ledger, third.run_id)
    assert at_third.n_trials == 3
    assert at_third.n_confirmatory == 1
    assert at_third.n_statistics == 2
    assert at_third.sharpe_variance == pytest.approx(np.var([0.01, 0.04], ddof=1))


def test_ledger_trials_refuse_runs_that_are_not_trials(ledger: Ledger) -> None:
    run = ledger.append(trial("f", 1, None, run_kind="selftest"), now=DAY, code_version="v")
    with pytest.raises(DataError, match="not a trial"):
        ledger_trials(ledger, run.run_id)
    with pytest.raises(LedgerError):
        ledger_trials(ledger, "r-20261221-9999")


def test_dsr_for_a_recorded_run_checks_the_stored_statistic(ledger: Ledger) -> None:
    x = series(5, mean=0.001)
    sharpe = float(x.mean() / x.std(ddof=1))
    ledger.append(trial("f", 1, sharpe * 0.5), now=DAY, code_version="v")
    good = ledger.append(trial("f", 2, sharpe), now=DAY, code_version="v")
    annual = ledger.append(trial("f", 3, sharpe * math.sqrt(250)), now=DAY, code_version="v")
    blank = ledger.append(trial("f", 4, None), now=DAY, code_version="v")

    result = deflated_sharpe_for_run(ledger, good.run_id, x, DsrConfig())
    assert isinstance(result, DeflatedSharpe)
    assert result.trials.n_trials == 2
    assert result.benchmark == pytest.approx(
        expected_max_sharpe(2, float(np.var([sharpe * 0.5, sharpe], ddof=1)))
    )
    with pytest.raises(DataError, match="per-observation Sharpe ratios"):
        deflated_sharpe_for_run(ledger, annual.run_id, x, DsrConfig())
    unchecked = deflated_sharpe_for_run(ledger, blank.run_id, x, DsrConfig())
    assert isinstance(unchecked, DeflatedSharpe)
    assert unchecked.trials.n_trials == 4
