"""Tests for the validation report (FR-V9). Series are synthetic and costs are test values."""

from __future__ import annotations

import json
import math
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError
from typer.testing import CliRunner

import systokardia.validation.report as report_module
from conftest import MakeRegistration
from systokardia.cli.app import app
from systokardia.core import ConfigError, DataError, LedgerError
from systokardia.core.rng import RunRng
from systokardia.data.home import DataHome
from systokardia.ledger import Ledger, RunInput, RunRecord
from systokardia.validation import (
    THRESHOLD_VERSIONS,
    BootstrapConfig,
    BootstrapInterval,
    CostModel,
    CpcvConfig,
    CrossValidationInput,
    ForecastBaselines,
    ForecastTest,
    LabeledObservations,
    PboConfig,
    ReportConfig,
    ReportInputs,
    ReportSettings,
    ReturnBaselines,
    ReturnTest,
    Section,
    TradedReturns,
    ValidationReport,
    WalkForwardConfig,
    WalkForwardInput,
    cpcv_report,
    deflated_sharpe_for_run,
    load_report,
    pbo,
    record_report,
    render_report,
    return_moments,
    returns_sha256,
    stationary_bootstrap,
    thresholds,
    validation_report,
    walk_forward_report,
)

Array = npt.NDArray[np.float64]
COSTS = CostModel(fee_bps=5.0, slippage_bps=5.0, source="test values")
FREE = CostModel(fee_bps=0.0, slippage_bps=0.0, source="test: no costs")
SETTINGS = ReportSettings(
    seed=3,
    costs=COSTS,
    pbo=PboConfig(n_blocks=4),
    bootstrap_resamples=200,
    correction_method="holm",
    evaluated_test="main",
)
T = 120
LABELS = LabeledObservations(obs_time=np.arange(T), label_end=np.arange(1, T + 1))
FOLDS = walk_forward_report(LABELS, WalkForwardConfig(train_size=40, test_size=20))
PATHS = cpcv_report(LABELS, CpcvConfig(n_groups=4, n_test_groups=2))


def noise(name: str, n: int = T) -> Array:
    """Synthetic noise with mean exactly zero and sample standard deviation 0.01."""
    x = RunRng(11).generator(name).standard_normal(n)
    result: Array = 0.01 * (x - x.mean()) / x.std(ddof=1)
    return result


def traded(net: npt.ArrayLike, costs: CostModel = COSTS) -> TradedReturns:
    """Gross returns that leave exactly ``net`` (up to rounding) at a turnover of one."""
    x = np.asarray(net, dtype=np.float64)
    return TradedReturns(x + costs.rate, np.ones(x.size))


@pytest.fixture
def ledger(tmp_path: Path) -> Iterator[Ledger]:
    with Ledger(tmp_path / "ledger.sqlite") as handle:
        yield handle


def add_trial(ledger: Ledger, index: int = 0, **overrides: Any) -> RunRecord:
    values: dict[str, Any] = {
        "kind": "test-strategy",
        "run_kind": "exploration",
        "config": {"index": index},
        "seed": 1,
        "family": "test-family",
        "result": {},
    }
    return ledger.append(RunInput(**(values | overrides)), code_version="v")


def add_check(ledger: Ledger, passed: object = True, **overrides: Any) -> str:
    values: dict[str, Any] = {
        "kind": "test-check",
        "run_kind": "known_answer",
        "config": {"passed": str(passed)},
        "seed": 1,
        "family": "ka-test",
        "result": {},
        "metrics": {"passed": passed},
    }
    return ledger.append(RunInput(**(values | overrides)), code_version="v").run_id


def one(ledger: Ledger, inputs: ReportInputs, **changes: Any) -> ValidationReport:
    run = add_trial(ledger)
    return validation_report(ledger, run.run_id, inputs, SETTINGS.model_copy(update=changes))


def strong_inputs(ledger: Ledger) -> ReportInputs:
    """Inputs with a large planted edge in every section."""
    good = noise("good") + 0.02
    trials = [noise(f"trial{i}") for i in range(3)]
    return ReportInputs(
        returns=traded(good),
        walk_forward=WalkForwardInput(traded(good), FOLDS),
        cross_validation=CrossValidationInput(PATHS, [traded(good)] * 3, traded(good)),
        trials=[traded(good), *(traded(x) for x in trials)],
        tests={"main": ReturnTest(traded(good)), "other": ReturnTest(traded(trials[0]))},
        baselines=ReturnBaselines(traded(good), {"flat": traded(trials[1])}),
        known_answer_runs=[add_check(ledger)],
    )


# Costs ----------------------------------------------------------------------------------------


def test_net_returns_by_hand() -> None:
    costs = CostModel(fee_bps=10.0, slippage_bps=15.0, source="test")
    series = TradedReturns([0.01, 0.0, -0.02], [1.0, 0.0, 2.0])
    np.testing.assert_allclose(series.net(costs), [0.0075, 0.0, -0.025], rtol=1e-15)


@given(
    st.lists(st.tuples(st.floats(-0.5, 0.5), st.floats(0.01, 5.0)), min_size=1, max_size=20),
    st.floats(0.0, 100.0),
    st.floats(0.0, 100.0),
)
@settings(deadline=None)
def test_higher_costs_never_raise_a_net_return(
    rows: list[tuple[float, float]], low: float, extra: float
) -> None:
    series = TradedReturns([r[0] for r in rows], [r[1] for r in rows])
    cheap = CostModel(fee_bps=low, slippage_bps=0.0, source="test")
    dear = CostModel(fee_bps=low, slippage_bps=extra, source="test")
    assert np.all(series.net(dear) <= series.net(cheap))
    assert np.all(series.net(cheap) <= np.asarray(series.gross))


@pytest.mark.parametrize(
    ("gross", "turnover", "message"),
    [
        ([0.1, 0.2], [1.0], "equal length"),
        ([], [], "non-empty"),
        ([[0.1]], [[1.0]], "equal length"),
        ([math.nan], [1.0], "finite"),
        ([0.1], [math.inf], "finite"),
        ([0.1], [-1.0], "negative"),
        ([0.1, 0.2], [0.0, 0.0], "zero everywhere"),
    ],
)
def test_bad_traded_returns_are_refused(gross: Any, turnover: Any, message: str) -> None:
    with pytest.raises(DataError, match=message):
        TradedReturns(gross, turnover)


def test_cost_model_has_no_defaults_and_needs_a_source() -> None:
    with pytest.raises(ValidationError):
        CostModel(fee_bps=1.0, slippage_bps=1.0)  # type: ignore[call-arg]
    for bad in ({"source": " "}, {"fee_bps": -1.0}, {"slippage_bps": math.inf}):
        with pytest.raises(ValidationError):
            CostModel(**({"fee_bps": 1.0, "slippage_bps": 1.0, "source": "x"} | bad))


def test_costs_can_turn_a_pass_into_a_fail(ledger: Ledger) -> None:
    # Gross 5 bps per observation against 10 bps of costs leaves -5 bps.
    series = TradedReturns(np.full(T, 0.0005), np.ones(T))
    inputs = ReportInputs(walk_forward=WalkForwardInput(series, FOLDS))
    free = one(ledger, inputs, costs=FREE).section("walk_forward")
    charged = one(ledger, inputs).section("walk_forward")
    assert (free.status, charged.status) == ("pass", "fail")
    assert charged.numbers["pooled_mean_return"] == pytest.approx(-0.0005)


def test_returns_without_costs_are_refused(ledger: Ledger) -> None:
    with pytest.raises(ConfigError, match="without a cost model"):
        one(ledger, ReportInputs(returns=traded(noise("a"))), costs=None)


# Thresholds -----------------------------------------------------------------------------------


#: Changing a published version is not allowed: add a new version and its digest instead.
PINNED = {1: "db3ff5d8e7abdb3cd4a2a917017e8e128810b79de084c9dd4c27a55d774c9ae1"}


def test_published_thresholds_never_change() -> None:
    assert {v: t.digest() for v, t in THRESHOLD_VERSIONS.items()} == PINNED
    assert all(t.version == v for v, t in THRESHOLD_VERSIONS.items())


def test_unknown_or_altered_thresholds_are_refused(ledger: Ledger) -> None:
    with pytest.raises(ConfigError, match="no thresholds version 99"):
        thresholds(99)
    config = one(ledger, ReportInputs()).config
    altered = config.model_dump() | {
        "thresholds": thresholds(1).model_copy(update={"dsr_pass": 0.5}).model_dump()
    }
    with pytest.raises(ValidationError, match="need a new version"):
        ReportConfig.model_validate(altered)


def test_threshold_values_are_part_of_the_config_hash(ledger: Ledger) -> None:
    report = one(ledger, ReportInputs())
    assert report.thresholds_hash == PINNED[1]
    assert report.config_hash == report.config.digest()
    assert '"dsr_pass":0.95' in report.config.canonical_json()


# Sections -------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("means", "status"),
    [
        ((0.01, 0.01, 0.01, -0.01), "pass"),
        ((0.05, 0.05, -0.01, -0.01), "warn"),  # half the folds is not more than half
        ((0.01, 0.01, 0.01, -0.09), "warn"),  # most folds positive, pooled negative
        ((0.01, -0.01, -0.01, -0.01), "fail"),
        ((0.0, 0.0, 0.0, 0.0), "fail"),
    ],
)
def test_walk_forward_flags(ledger: Ledger, means: tuple[float, ...], status: str) -> None:
    net = np.concatenate([np.full(40, 9.0), *(np.full(20, m) for m in means)])
    series = TradedReturns(net, np.ones(T))
    section = one(
        ledger, ReportInputs(walk_forward=WalkForwardInput(series, FOLDS)), costs=FREE
    ).section("walk_forward")
    assert section.status == status
    # The training window's returns of 9.0 are not part of the pooled result.
    assert section.numbers["pooled_mean_return"] == pytest.approx(sum(means) / 4, abs=1e-15)
    assert section.numbers["n_positive_folds"] == sum(m > 0 for m in means)
    assert [row["test_start"] for row in section.table] == [40, 60, 80, 100]


@pytest.mark.parametrize(
    ("means", "status"),
    [((0.01, 0.01, 0.01), "pass"), ((-0.01, 0.01, 0.01), "warn"), ((-0.01, -0.01, 0.01), "fail")],
)
def test_cross_validation_flags(ledger: Ledger, means: tuple[float, ...], status: str) -> None:
    assert len(PATHS.paths) == 3
    paths = [traded(noise(str(i)) + m) for i, m in enumerate(means)]
    section = one(
        ledger, ReportInputs(cross_validation=CrossValidationInput(PATHS, paths))
    ).section("cross_validation")
    assert section.status == status
    # Sharpe ratios are means / 0.01; the 5% quantile lies 0.1 of the way from the lowest one.
    sharpes = sorted(m / 0.01 for m in means)
    assert section.numbers["quantile_sharpe"] == pytest.approx(
        sharpes[0] + 0.1 * (sharpes[1] - sharpes[0])
    )
    assert section.numbers["median_sharpe"] == pytest.approx(sharpes[1])
    assert section.numbers["purged_kfold_sharpe"] is None


def test_a_constant_path_is_not_run(ledger: Ledger) -> None:
    paths = [traded(noise("a")), traded(noise("b")), TradedReturns(np.zeros(T), np.zeros(T))]
    section = one(
        ledger, ReportInputs(cross_validation=CrossValidationInput(PATHS, paths))
    ).section("cross_validation")
    assert section.status == "not_run"
    assert "constant" in (section.reason or "")
    assert len(section.table) == 3


@pytest.mark.parametrize(
    ("value", "status"),
    [(0.95, "pass"), (0.9499, "warn"), (0.90, "warn"), (0.8999, "fail")],
)
def test_deflated_sharpe_flags(
    ledger: Ledger, monkeypatch: pytest.MonkeyPatch, value: float, status: str
) -> None:
    def fixed(*args: Any) -> Any:
        return deflated_sharpe_for_run(*args).model_copy(update={"dsr": value})

    monkeypatch.setattr(report_module, "deflated_sharpe_for_run", fixed)
    section = one(ledger, ReportInputs(returns=traded(noise("a") + 0.001))).section(
        "deflated_sharpe"
    )
    assert (section.status, section.numbers["dsr"]) == (status, value)


@pytest.mark.parametrize(
    ("value", "status"), [(0.05, "pass"), (0.0501, "warn"), (0.5, "warn"), (0.5001, "fail")]
)
def test_pbo_flags(
    ledger: Ledger, monkeypatch: pytest.MonkeyPatch, value: float, status: str
) -> None:
    def fixed(*args: Any) -> Any:
        return pbo(*args).model_copy(update={"pbo": value})

    monkeypatch.setattr(report_module, "pbo", fixed)
    trials = [traded(noise("a")), traded(noise("b"))]
    section = one(ledger, ReportInputs(trials=trials)).section("pbo")
    assert (section.status, section.numbers["pbo"]) == (status, value)
    assert (section.numbers["n_trials_given"], section.numbers["n_trials_in_ledger"]) == (2, 1)


@pytest.mark.parametrize(
    ("lower95", "lower90", "status"),
    [(0.1, 0.2, "pass"), (0.0, 0.1, "warn"), (-0.1, 0.0, "fail")],
)
def test_bootstrap_flags(
    ledger: Ledger, monkeypatch: pytest.MonkeyPatch, lower95: float, lower90: float, status: str
) -> None:
    def fixed(values: Array, config: BootstrapConfig, rng: RunRng) -> Any:
        result = stationary_bootstrap(values, config, rng)
        assert isinstance(result, BootstrapInterval)
        lower = lower95 if config.confidence == 0.95 else lower90
        return result.model_copy(update={"lower": lower})

    monkeypatch.setattr(report_module, "stationary_bootstrap", fixed)
    section = one(ledger, ReportInputs(returns=traded(noise("a")))).section("bootstrap")
    assert section.status == status
    assert [row["lower"] for row in section.table] == [lower95, lower90]


def test_bootstrap_matches_the_method(ledger: Ledger) -> None:
    net = noise("a") + 0.002
    section = one(ledger, ReportInputs(returns=traded(net))).section("bootstrap")
    direct = stationary_bootstrap(
        traded(net).net(COSTS), BootstrapConfig(statistic="sharpe", n_resamples=200), RunRng(3)
    )
    assert isinstance(direct, BootstrapInterval)
    assert (section.table[0]["lower"], section.table[0]["upper"]) == (direct.lower, direct.upper)


@pytest.mark.parametrize(
    ("p", "status"),
    [((0.02, 0.9), "pass"), ((0.03, 0.9), "warn"), ((0.06, 0.01), "fail")],
)
def test_multiple_testing_flags_follow_the_evaluated_test(
    ledger: Ledger, monkeypatch: pytest.MonkeyPatch, p: tuple[float, float], status: str
) -> None:
    values = iter(p)
    monkeypatch.setattr(report_module._Builder, "_p_value", lambda self, test: next(values))
    test = ReturnTest(traded(noise("a")))
    section = one(ledger, ReportInputs(tests={"main": test, "other": test})).section(
        "multiple_testing"
    )
    assert section.status == status
    # Holm with two tests: the smaller p-value is doubled.
    expected = 2 * p[0] if p[0] < p[1] else max(p[0], 2 * p[1])
    assert section.numbers["adjusted_p_value"] == pytest.approx(expected)
    assert section.numbers["p_value"] == p[0]


def test_p_values_of_return_and_forecast_tests(ledger: Ledger) -> None:
    net = noise("a") + 0.001
    small, large = np.abs(noise("b")), np.abs(noise("c")) + 0.002
    tests: dict[str, ReturnTest | ForecastTest] = {
        "main": ReturnTest(traded(net)),
        "main2": ReturnTest(traded(net), "two-sided"),
        "loss": ForecastTest(small, large),
        "loss2": ForecastTest(small, large, "two-sided"),
    }
    table = one(ledger, ReportInputs(tests=tests)).section("multiple_testing").table
    p = {str(row["test"]): row["p_value"] for row in table}
    m = return_moments(net)
    assert not hasattr(m, "reason")
    # One-sided p-value of the Sharpe ratio 0.1: 1 - PSR(0), written out from the moments.
    sr, g3, g4 = 0.1, m.skewness, m.kurtosis
    z = sr * math.sqrt(T - 1) / math.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr**2)
    assert p["main"] == pytest.approx(0.5 * math.erfc(z / math.sqrt(2)), rel=1e-9)
    assert p["main2"] == pytest.approx(2 * float(p["main"] or 0))
    assert p["loss2"] == pytest.approx(2 * float(p["loss"] or 0))
    assert {str(r["test"]): r["basis"] for r in table}["loss"] == "losses"


@pytest.mark.parametrize(
    ("shift", "status"), [((0.02, 0.02), "pass"), ((0.02, 1e-5), "warn"), ((0.02, -0.001), "fail")]
)
def test_baseline_flags(ledger: Ledger, shift: tuple[float, float], status: str) -> None:
    loss = noise("loss")
    others = {
        "garch": loss + noise("x") / 10 + shift[0],
        "naive": loss + noise("y") / 10 + shift[1],
    }
    # Forecast losses involve no trades, so no cost model is needed.
    report = one(ledger, ReportInputs(baselines=ForecastBaselines(loss, others)), costs=None)
    section = report.section("baselines")
    assert section.status == status
    assert section.numbers["n_baselines"] == 2
    assert [row["baseline"] for row in section.table] == ["garch", "naive"]
    assert section.table[1]["mean_loss_difference"] == pytest.approx(-shift[1])
    assert "no traded returns" in render_report(report)


def test_known_answers_come_from_the_ledger(ledger: Ledger) -> None:
    good, bad = add_check(ledger), add_check(ledger, passed=False)
    section = one(ledger, ReportInputs(known_answer_runs=[bad, good])).section("known_answers")
    assert section.status == "fail"
    assert section.numbers == {"n_checks": 2, "n_failed": 1}
    assert [row["passed"] for row in section.table] == [True, False]


def test_runs_that_are_not_known_answer_checks_are_refused(ledger: Ledger) -> None:
    trial = add_trial(ledger, 5, metrics={"passed": True}).run_id
    for run_id in (trial, add_check(ledger, passed=1), add_check(ledger, metrics={})):
        with pytest.raises(DataError, match="not a known_answer run"):
            one(ledger, ReportInputs(known_answer_runs=[run_id]))
    with pytest.raises(LedgerError):
        one(ledger, ReportInputs(known_answer_runs=["r-20200101-0001"]))


def test_methods_without_a_value_are_not_run(ledger: Ledger) -> None:
    short = traded(noise("s", 10))
    constant = np.ones(T)
    report = one(
        ledger,
        ReportInputs(
            returns=short,
            trials=[short],
            tests={"main": ReturnTest(short)},
            baselines=ForecastBaselines(constant, {"same": constant}),
        ),
    )
    assert {s.status for s in report.sections} == {"not_run"}
    reasons = {s.key: s.reason or "" for s in report.sections}
    assert "min_observations" in reasons["deflated_sharpe"]
    assert "min_observations" in reasons["bootstrap"]
    assert "at least 2" in reasons["pbo"]
    assert reasons["multiple_testing"].startswith("test main has no p-value")
    assert "identical losses" in reasons["baselines"]
    forecast = {"main": ForecastTest(constant, constant)}
    section = one(ledger, ReportInputs(tests=dict(forecast))).section("multiple_testing")
    assert "identical losses" in (section.reason or "")


# Whole report ---------------------------------------------------------------------------------


def test_an_empty_report_is_incomplete_and_never_a_pass(ledger: Ledger) -> None:
    report = one(ledger, ReportInputs())
    assert len(report.sections) == 8
    assert all(s.status == "not_run" and s.reason for s in report.sections)
    assert (report.validity, report.overall) == ("not_established", "incomplete")
    assert "Validity not established" in render_report(report)


def test_a_planted_edge_passes_every_section(ledger: Ledger) -> None:
    report = one(ledger, strong_inputs(ledger))
    assert {s.key: s.status for s in report.sections if s.status != "pass"} == {}
    assert (report.validity, report.overall) == ("valid", "pass")


def test_a_failed_known_answer_makes_the_whole_report_invalid(ledger: Ledger) -> None:
    inputs = strong_inputs(ledger)
    bad = add_check(ledger, passed=False)
    report = one(ledger, replace(inputs, known_answer_runs=[*inputs.known_answer_runs, bad]))
    assert (report.validity, report.overall) == ("invalid", "invalid")
    text = render_report(report)
    assert text.splitlines()[1].startswith("REPORT NOT VALID")
    assert text.count("PASS (not valid)") == 7


@pytest.mark.parametrize(
    ("statuses", "expected"),
    [
        ({}, ("valid", "pass")),
        ({"pbo": "warn"}, ("valid", "warn")),
        ({"pbo": "warn", "bootstrap": "not_run"}, ("valid", "incomplete")),
        ({"pbo": "fail", "bootstrap": "not_run"}, ("valid", "fail")),
        ({"known_answers": "not_run"}, ("not_established", "incomplete")),
        ({"known_answers": "not_run", "pbo": "fail"}, ("not_established", "fail")),
        ({"known_answers": "fail"}, ("invalid", "invalid")),
        ({"known_answers": "fail", "pbo": "fail"}, ("invalid", "invalid")),
    ],
)
def test_overall_flag_is_the_worst_one(statuses: dict[str, Any], expected: tuple[str, str]) -> None:
    sections = [
        Section(
            key=key,
            title=title,
            status=statuses.get(key, "pass"),
            reason="r" if statuses.get(key) == "not_run" else None,
            rule="r",
            thresholds={},
            numbers={},
        )
        for key, title in report_module.TITLES.items()
    ]
    assert report_module._verdict(sections) == expected


def test_reports_are_deterministic_and_round_trip(ledger: Ledger) -> None:
    run = add_trial(ledger)
    inputs = strong_inputs(ledger)
    first = validation_report(ledger, run.run_id, inputs, SETTINGS)
    second = validation_report(ledger, run.run_id, inputs, SETTINGS)
    assert first.canonical_json() == second.canonical_json()
    parsed = ValidationReport.model_validate_json(first.canonical_json())
    assert parsed == first
    assert parsed.digest() == first.digest()


def test_a_report_cannot_state_flags_that_do_not_follow(ledger: Ledger) -> None:
    data = one(ledger, ReportInputs()).model_dump()
    for change, message in (
        ({"overall": "pass"}, "must follow"),
        ({"thresholds_hash": "0" * 64}, "do not match the config"),
        ({"sections": data["sections"][1:]}, "all eight sections"),
    ):
        with pytest.raises(ValidationError, match=message):
            ValidationReport.model_validate(data | change)
    section = data["sections"][0] | {"reason": None}
    with pytest.raises(ValidationError, match="reason is given"):
        Section.model_validate(section)


def test_every_number_is_rendered_next_to_its_flag(ledger: Ledger) -> None:
    report = one(ledger, strong_inputs(ledger))
    text = render_report(report)
    blocks = text.split("\n\n")
    assert len(blocks) == 9
    for section, block in zip(report.sections, blocks[1:], strict=True):
        assert f"{section.title}: PASS" in block.splitlines()[0]
        assert all(f"   {name}: " in block for name in section.numbers)
        assert block.count("\n   - ") == len(section.table)
    assert "fee 5 bps plus slippage 5 bps of traded notional; source: test values" in blocks[0]
    assert f"thresholds: v1, sha256 {PINNED[1]}" in blocks[0]


def test_null_results_are_rendered_like_positive_ones(ledger: Ledger) -> None:
    good = one(ledger, strong_inputs(ledger))
    null = noise("null")
    inputs = replace(
        strong_inputs(ledger),
        returns=traded(null),
        walk_forward=WalkForwardInput(traded(null), FOLDS),
    )
    weak = one(ledger, inputs)
    assert weak.section("deflated_sharpe").status == "fail"
    # Skip the title line, which names the run.
    a, b = (render_report(r).splitlines()[1:] for r in (good, weak))
    # The same section headings and named numbers appear, in the same order.
    names = [[line.split()[:1] for line in lines] for lines in (a, b)]
    assert names[0] == names[1]


def test_inputs_that_do_not_fit_are_refused(ledger: Ledger) -> None:
    short, full = traded(noise("s", 60)), traded(noise("f"))
    cases: list[tuple[ReportInputs, str]] = [
        (ReportInputs(walk_forward=WalkForwardInput(short, FOLDS)), "the folds cover 120"),
        (ReportInputs(cross_validation=CrossValidationInput(PATHS, [full])), "3 CPCV paths"),
        (
            ReportInputs(cross_validation=CrossValidationInput(PATHS, [full] * 3, short)),
            "120 observations",
        ),
        (ReportInputs(trials=[full, short]), "same length"),
    ]
    for inputs, message in cases:
        with pytest.raises(DataError, match=message):
            one(ledger, inputs)
    tests = ReportInputs(tests={"main": ReturnTest(full)})
    for change in ({"correction_method": None}, {"evaluated_test": "absent"}):
        with pytest.raises(ConfigError, match="evaluated_test"):
            one(ledger, tests, **change)


# Ledger ---------------------------------------------------------------------------------------


def test_net_returns_must_match_what_the_run_recorded(ledger: Ledger) -> None:
    series = traded(noise("a") + 0.001)
    net = series.net(COSTS)
    moments = return_moments(net)
    good = add_trial(
        ledger,
        1,
        returns_hash=returns_sha256(net),
        statistic=moments.sharpe,  # type: ignore[union-attr]
    )
    inputs = ReportInputs(returns=series)
    report = validation_report(ledger, good.run_id, inputs, SETTINGS)
    assert report.returns_hash == good.returns_hash
    gross = add_trial(ledger, 2, returns_hash=returns_sha256(series.gross))
    with pytest.raises(DataError, match="after the same costs"):
        validation_report(ledger, gross.run_id, inputs, SETTINGS)
    before = add_trial(ledger, 3, statistic=0.5)
    with pytest.raises(DataError, match="stored statistic"):
        validation_report(ledger, before.run_id, inputs, SETTINGS)


def test_trials_are_counted_as_of_the_evaluated_run(ledger: Ledger) -> None:
    add_trial(ledger, 1)
    add_trial(ledger, 2, run_kind="abandoned", reason="test")
    add_trial(ledger, 3, family="other-family")
    run = add_trial(ledger, 4)
    add_trial(ledger, 5)
    trials = validation_report(ledger, run.run_id, ReportInputs(), SETTINGS).trials
    assert (trials.total, trials.exploration, trials.abandoned, trials.confirmatory) == (3, 2, 1, 0)


def test_only_trials_can_be_reported(ledger: Ledger) -> None:
    with pytest.raises(DataError, match="not a trial"):
        validation_report(ledger, add_check(ledger), ReportInputs(), SETTINGS)


def test_registration_and_deviations(
    ledger: Ledger, make_registration: MakeRegistration, tmp_path: Path
) -> None:
    analysis = {"split": "s", "alpha": 0.01, "multiple_testing": "none", "null_rule": "n"}
    registration = ledger.register(make_registration(analysis=analysis))
    run = add_trial(
        ledger,
        run_kind="confirmatory",
        config={"window": 256, "variant": "log-interval"},
        data_hash="e" * 64,
        registration_id=registration.registration_id,
        segment="evaluation",
        manifest_hash="ab" * 32,
    )
    home = DataHome.resolve(tmp_path / "home")
    tests = {"main": ReturnTest(traded(noise("a")))}
    report = validation_report(ledger, run.run_id, ReportInputs(tests=tests), SETTINGS)
    summary = report.registration
    assert summary is not None
    assert summary.registration_id == registration.registration_id
    assert summary.evaluation_passes == 1
    assert [h.id for h in summary.hypotheses] == ["t1"]
    assert summary.deviations == (
        "alpha is 0.05, registered 0.01",
        "correction method is holm, registered none",
    )
    text = render_report(report)
    assert "hypothesis t1: Test statement" in text
    assert "deviation: alpha is 0.05" in text

    # A family counts as reported only once a valid report covers a confirmatory run.
    record_report(ledger, home, report)
    assert ledger.family_summaries()[0].status == "unreported"
    checked = ReportInputs(tests=tests, known_answer_runs=[add_check(ledger)])
    valid = validation_report(ledger, run.run_id, checked, SETTINGS)
    assert valid.overall == "fail"
    record_report(ledger, home, valid)
    assert ledger.family_summaries()[0].status == "reported"
    assert ledger.verify_chain() == []


def test_recorded_reports_do_not_count_and_can_be_read_back(ledger: Ledger, tmp_path: Path) -> None:
    home = DataHome.resolve(tmp_path / "home")
    report = one(ledger, strong_inputs(ledger))
    before = ledger.trial_count("test-family")
    record = record_report(ledger, home, report)
    assert (record.run_kind, record.counted, record.trial_index) == ("report", False, None)
    assert ledger.trial_count("test-family") == before
    assert record.config_hash == report.config_hash
    assert record.result_hash == report.digest()
    assert record.metrics["thresholds_version"] == 1
    assert record.metrics["thresholds_hash"] == PINNED[1]
    assert record.metrics["section.pbo"] == "pass"
    assert load_report(ledger, home, record.run_id) == report
    assert [p.name for p in home.results_dir.iterdir()] == [f"{record.run_id}.json"]
    assert ledger.verify_chain() == []


def test_damaged_missing_and_foreign_files(ledger: Ledger, tmp_path: Path) -> None:
    home = DataHome.resolve(tmp_path / "home")
    record = record_report(ledger, home, one(ledger, ReportInputs()))
    path = home.results_dir / f"{record.run_id}.json"
    path.write_text(path.read_text().replace("incomplete", "pass"))
    with pytest.raises(DataError, match="it was changed"):
        load_report(ledger, home, record.run_id)
    path.unlink()
    with pytest.raises(DataError, match="cannot read report file"):
        load_report(ledger, home, record.run_id)
    with pytest.raises(DataError, match="not a validation report"):
        load_report(ledger, home, add_trial(ledger).run_id)
    other = ledger.append(
        RunInput(kind="x", run_kind="report", config={}, seed=1, family="f", result={"a": 1})
    )
    (home.results_dir / f"{other.run_id}.json").write_text('{"a":1}')
    with pytest.raises(DataError, match="not a report this version can read"):
        load_report(ledger, home, other.run_id)


def test_an_existing_results_file_is_never_replaced(ledger: Ledger, tmp_path: Path) -> None:
    home = DataHome.resolve(tmp_path / "home")
    report = one(ledger, ReportInputs())
    first = record_report(ledger, home, report)
    day, number = first.run_id[:11], int(first.run_id[11:])
    taken = home.results_dir / f"{day}{number + 1:04d}.json"
    taken.write_text("keep")
    with pytest.raises(DataError, match="was not written"):
        record_report(ledger, home, report)
    assert taken.read_text() == "keep"
    assert len(list(home.results_dir.iterdir())) == 2


def test_cli_report_show(tmp_path: Path) -> None:
    home = DataHome.resolve(tmp_path / "home")
    home.ensure()
    with Ledger(home.ledger_path) as ledger:
        report = one(ledger, strong_inputs(ledger))
        run_id = record_report(ledger, home, report).run_id
        trial = report.run.run_id
    runner = CliRunner()
    args = ["report", "show", run_id, "--home", str(home.root)]
    text = runner.invoke(app, args)
    assert text.exit_code == 0
    assert text.output == render_report(report)
    as_json = runner.invoke(app, [*args, "--json"])
    assert ValidationReport.model_validate(json.loads(as_json.output)) == report
    wrong = runner.invoke(app, ["report", "show", trial, "--home", str(home.root)])
    assert wrong.exit_code == 1
    assert "not a validation report" in wrong.output
