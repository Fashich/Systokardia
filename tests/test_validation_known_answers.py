"""Known-answer suite of the validation harness (P1-18, goal G1, methodology 7.3.1).

``test_suite_check_passes`` runs the published sizes of :data:`SUITE` and is marked ``slow``. The
gate and CI run it on every push, not nightly, so that a broken method stops the change that broke
it. Budget: two minutes for all slow tests
together. ``pytest -m "not slow"`` skips them while working on something else.

Seeds: one fixed seed (2026) starts every named stream, and each replication draws new returns
from them, so 1000 replications are 1000 independent experiments. Before the seed was fixed here,
other seeds were measured too; docs/METHODOLOGY.md has the ranges.

The fast tests show that the checks can fail: each one breaks a method on purpose.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

import systokardia.runs.validation_checks as checks
from systokardia.core import ConfigError
from systokardia.data import DataHome
from systokardia.ledger import Ledger, RunInput
from systokardia.runs import verify_run
from systokardia.runs.validation_checks import (
    FAMILY,
    SUITE,
    BootstrapCheckConfig,
    CalibrationCheckConfig,
    CheckConfig,
    CorrectionCheckConfig,
    Measurement,
    PboCheckConfig,
    SelectionConfig,
    SingleConfig,
    measure_mean,
    measure_rate,
    measurements,
    record_validation_check,
)
from systokardia.validation import (
    BootstrapInterval,
    CalibrationConfig,
    CalibrationResult,
    DsrConfig,
    NotComputable,
    ReportInputs,
    ReportSettings,
    TrialCounts,
    correct_p_values,
    deflated_sharpe,
    mincer_zarnowitz,
    pbo,
    stationary_bootstrap,
    validation_report,
)

SEED = 2026
NOW = datetime(2026, 12, 26, 9, 0, tzinfo=UTC)
#: Small enough to be fast. The planted edge is large so that the power rule can pass.
SMALL = SingleConfig(n_replications=60, n_obs=60, sharpe=1.0)


@pytest.fixture
def ledger(tmp_path: Path) -> Iterator[Ledger]:
    with Ledger(tmp_path / "ledger.sqlite3") as handle:
        yield handle


def failures(found: tuple[Measurement, ...]) -> list[str]:
    return [m.describe() for m in found if not m.passed]


def names(found: tuple[Measurement, ...]) -> set[str]:
    return {m.name for m in found if not m.passed}


# The suite


@pytest.mark.slow
@pytest.mark.parametrize("config", SUITE, ids=lambda c: type(c).__name__)
def test_suite_check_passes(ledger: Ledger, config: CheckConfig) -> None:
    record, found = record_validation_check(ledger, config, seed=SEED, now=NOW)
    problems = failures(found)
    assert not problems, "known-answer tolerance exceeded:\n" + "\n".join(problems)
    assert record.metrics["passed"] is True
    assert (record.run_kind, record.family, record.counted) == ("known_answer", FAMILY, False)
    assert ledger.trial_count(FAMILY) == 0


def test_suite_covers_every_check() -> None:
    assert {type(c) for c in SUITE} == set(checks._CHECKS)


# Tolerances


def test_near_uses_the_binomial_range() -> None:
    # Binomial(10, 0.5): P(X <= 1) = 11 / 1024 and P(X <= 2) = 56 / 1024.
    result = measure_rate("r", "near", [True] * 2 + [False] * 8, 0.5, 0.1)
    assert (result.lower, result.upper, result.passed) == (0.2, 0.8, True)
    assert not measure_rate("r", "near", [True] + [False] * 9, 0.5, 0.1).passed
    assert not measure_rate("r", "near", [True] * 9 + [False], 0.5, 0.1).passed


def test_a_shortfall_moves_only_the_lower_bound() -> None:
    hits = [True] * 93 + [False] * 7
    exact = measure_rate("r", "near", hits, 0.95, 0.01)
    allowed = measure_rate("r", "near", hits, 0.95, 0.01, shortfall=0.05)
    assert exact.lower is not None
    assert allowed.lower is not None
    assert allowed.lower < exact.lower
    assert allowed.upper == exact.upper


def test_an_excess_moves_only_the_upper_bound() -> None:
    hits = [True] * 7 + [False] * 93
    exact = measure_rate("r", "near", hits, 0.05, 0.01)
    allowed = measure_rate("r", "near", hits, 0.05, 0.01, excess=0.05)
    assert exact.upper is not None
    assert allowed.upper is not None
    assert allowed.upper > exact.upper
    assert allowed.lower == exact.lower


def test_one_sided_rules_need_evidence() -> None:
    # Binomial(10, 0.5): P(X >= 9) = P(X <= 1) = 11 / 1024, about 0.011.
    def passed(rule: Any, count: int) -> bool:
        hits = [True] * count + [False] * (10 - count)
        return measure_rate("r", rule, hits, 0.5, 0.02).passed

    assert passed("at_least", 9)
    assert not passed("at_least", 8)
    assert passed("at_most", 1)
    assert not passed("at_most", 2)


def test_mean_rule_uses_the_standard_error() -> None:
    # Mean 0.5, sd 1 / sqrt(3), standard error 1 / sqrt(12) = 0.2887; 1.96 times that is 0.5658.
    values = [0.0, 1.0, 0.0, 1.0]
    result = measure_mean("m", values, 0.0, 0.05)
    assert result.upper == pytest.approx(0.5658, abs=1e-4)
    assert result.passed
    assert not measure_mean("m", values, 1.1, 0.05).passed


def test_impossible_measurements_are_refused() -> None:
    with pytest.raises(ConfigError, match="no replications"):
        measure_rate("r", "near", [], 0.5, 0.01)
    with pytest.raises(ConfigError, match="too few"):
        measure_rate("r", "at_least", [True] * 3, 0.8, 0.001)
    with pytest.raises(ConfigError, match="not a rule for rates"):
        measure_rate("r", "mean_near", [True], 0.5, 0.01)
    with pytest.raises(ConfigError, match="at least 2"):
        measure_mean("m", [0.5], 0.5, 0.01)


def test_message_names_the_value_and_the_tolerance() -> None:
    text = measure_rate("rate_x", "near", [True] * 10, 0.5, 0.1).describe()
    assert "rate_x" in text
    assert "observed 1.0000 over 10 replications is OUTSIDE [0.2000, 0.8000]" in text
    assert "[-inf, " in measure_rate("r", "at_most", [False] * 200, 0.5, 0.1).describe()
    assert ", inf]" in measure_rate("r", "at_least", [True] * 200, 0.5, 0.1).describe()


# Configuration


@pytest.mark.parametrize(
    ("config_type", "fields"),
    [
        (SingleConfig, {"n_replications": 1, "sharpe": 0.2}),
        (SingleConfig, {"n_replications": 10, "sharpe": 0.0}),
        (PboCheckConfig, {"n_replications": 10, "sharpe": 0.2, "n_trials": 5, "n_blocks": 4}),
        (
            CorrectionCheckConfig,
            {"n_replications": 10, "sharpe": 0.2, "n_trials": 5, "n_planted": 5},
        ),
    ],
)
def test_bad_configs_are_rejected(config_type: type[CheckConfig], fields: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        config_type.model_validate(fields)


def test_unknown_check_and_value_without_a_result_are_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(ConfigError, match="no validation check"):
        measurements(CheckConfig(n_replications=10), SEED)
    monkeypatch.setattr(checks, "deflated_sharpe", lambda *_: NotComputable(reason="test reason"))
    with pytest.raises(ConfigError, match="test reason"):
        measurements(SMALL, SEED)


# The checks fail when a method is broken


def test_selection_check_catches_a_missing_deflation(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_deflation(returns: Any, trials: TrialCounts, config: DsrConfig) -> Any:
        return deflated_sharpe(returns, TrialCounts(**(dict(trials) | {"n_trials": 1})), config)

    config = SelectionConfig(n_replications=150, n_obs=60, sharpe=1.0, n_trials=10)
    assert failures(measurements(config, SEED)) == []
    monkeypatch.setattr(checks, "deflated_sharpe", no_deflation)
    assert names(measurements(config, SEED)) == {"best_of_zero_edge_dsr_rate"}


def test_single_check_catches_a_wrong_standard_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def overconfident(returns: Any, trials: TrialCounts, config: DsrConfig) -> Any:
        # Four copies of the data claim half the true standard error.
        return deflated_sharpe(np.tile(returns, 4), trials, config)

    config = SingleConfig(n_replications=300, n_obs=60, sharpe=1.0)
    assert failures(measurements(config, SEED)) == []
    monkeypatch.setattr(checks, "deflated_sharpe", overconfident)
    assert names(measurements(config, SEED)) == {"zero_edge_dsr_rate"}


def test_pbo_check_catches_a_biased_value(monkeypatch: pytest.MonkeyPatch) -> None:
    def biased(returns: Any, config: Any) -> Any:
        report = pbo(returns, config)
        assert not isinstance(report, NotComputable)
        return report.model_copy(update={"pbo": report.pbo / 2})

    config = PboCheckConfig(n_replications=60, n_obs=120, sharpe=1.5, n_trials=6, n_blocks=4)
    assert failures(measurements(config, SEED)) == []
    monkeypatch.setattr(checks, "pbo", biased)
    assert names(measurements(config, SEED)) == {"zero_edge_mean_pbo"}


def test_correction_check_catches_a_missing_correction(monkeypatch: pytest.MonkeyPatch) -> None:
    def uncorrected(p_values: Any, config: Any) -> Any:
        report = correct_p_values(p_values, config)
        assert not isinstance(report, NotComputable)
        tests = tuple(
            t.model_copy(update={"rejected": t.p_value <= config.alpha}) for t in report.tests
        )
        return report.model_copy(
            update={"tests": tests, "n_rejected": sum(t.rejected for t in tests)}
        )

    config = CorrectionCheckConfig(
        n_replications=150, n_obs=120, sharpe=1.0, n_trials=10, n_planted=2
    )
    assert failures(measurements(config, SEED)) == []
    monkeypatch.setattr(checks, "correct_p_values", uncorrected)
    assert names(measurements(config, SEED)) == {
        "zero_edge_any_holm_rate",
        "mixed_bh_false_discovery_share",
    }


def test_bootstrap_check_catches_a_narrow_interval(monkeypatch: pytest.MonkeyPatch) -> None:
    def narrow(*args: Any) -> Any:
        result = stationary_bootstrap(*args)
        assert isinstance(result, BootstrapInterval)
        half = (result.upper - result.lower) / 4
        return result.model_copy(
            update={"lower": result.estimate - half, "upper": result.estimate + half}
        )

    config = BootstrapCheckConfig(
        n_replications=200, n_obs=100, sharpe=1.0, n_resamples=200, max_shortfall=0.03
    )
    assert failures(measurements(config, SEED)) == []
    monkeypatch.setattr(checks, "stationary_bootstrap", narrow)
    assert names(measurements(config, SEED)) == {"zero_edge_coverage"}


#: Overlapping five-step forecasts with strong defects, so that few replications are enough.
CALIBRATION = CalibrationCheckConfig(
    n_replications=200, n_obs=400, horizon=5, shift=1.0, flatness=0.2, max_excess=0.03
)


def _changed(**update: Any) -> Any:
    """The calibration test with a changed result."""

    def run(realized: Any, forecast: Any, config: CalibrationConfig, *, weighting: Any) -> Any:
        result = mincer_zarnowitz(realized, forecast, config, weighting=weighting)
        assert isinstance(result, CalibrationResult)
        return result.model_copy(update={k: f(result) for k, f in update.items()})

    return run


def test_calibration_check_catches_ignored_overlap(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_hac(realized: Any, forecast: Any, config: CalibrationConfig, *, weighting: Any) -> Any:
        plain = CalibrationConfig(horizon=1, lags=0)
        return mincer_zarnowitz(realized, forecast, plain, weighting=weighting)

    assert failures(measurements(CALIBRATION, SEED)) == []
    monkeypatch.setattr(checks, "mincer_zarnowitz", no_hac)
    assert names(measurements(CALIBRATION, SEED)) == {
        "calibrated_weighted_rejection_rate",
        "calibrated_level_rejection_rate",
    }


def test_calibration_check_catches_a_test_of_the_slope_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def slope_only(r: CalibrationResult) -> float:
        return math.erfc(abs(r.slope - 1.0) / r.se_slope / math.sqrt(2.0))

    monkeypatch.setattr(checks, "mincer_zarnowitz", _changed(p_value=slope_only))
    broken = names(measurements(CALIBRATION, SEED))
    assert {"shifted_weighted_power", "shifted_level_power"} <= broken


def test_calibration_check_catches_a_test_that_never_rejects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(checks, "mincer_zarnowitz", _changed(p_value=lambda _: 1.0))
    assert len(names(measurements(CALIBRATION, SEED))) == 6


def test_calibration_check_catches_a_log_regression(monkeypatch: pytest.MonkeyPatch) -> None:
    def on_logs(realized: Any, forecast: Any, config: CalibrationConfig, *, weighting: Any) -> Any:
        del weighting
        return mincer_zarnowitz(np.log(realized), np.log(forecast), config, weighting="level")

    monkeypatch.setattr(checks, "mincer_zarnowitz", on_logs)
    assert "calibrated_weighted_rejection_rate" in names(measurements(CALIBRATION, SEED))


# Ledger and report


def test_recorded_check_can_be_verified(ledger: Ledger, tmp_path: Path) -> None:
    record, _ = record_validation_check(ledger, SMALL, seed=SEED, now=NOW)
    home = DataHome.resolve(tmp_path / "home")
    report = verify_run(ledger, record.run_id, home=home, now=NOW, code_version=record.code_version)
    assert report.outcome == "pass"
    assert ledger.trial_count(FAMILY) == 0


@pytest.mark.parametrize("broken", [False, True])
def test_report_validity_follows_the_recorded_check(
    ledger: Ledger, monkeypatch: pytest.MonkeyPatch, broken: bool
) -> None:
    if broken:
        monkeypatch.setattr(
            checks, "_ONE_TRIAL", TrialCounts(n_trials=2, n_statistics=2, sharpe_variance=4.0)
        )
    check, found = record_validation_check(ledger, SMALL, seed=SEED, now=NOW)
    assert bool(failures(found)) is broken
    trial = ledger.append(
        RunInput(
            kind="test-strategy",
            run_kind="exploration",
            config={},
            seed=1,
            family="test-family",
            result={},
        )
    )
    inputs = ReportInputs(known_answer_runs=[check.run_id])
    report = validation_report(ledger, trial.run_id, inputs, ReportSettings(seed=1))
    assert report.validity == ("invalid" if broken else "valid")
