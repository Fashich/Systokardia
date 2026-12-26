"""The validation report (FR-V9): nine flagged sections with the numbers behind each flag.

Rules the report keeps:

- Flags follow a published version of :mod:`systokardia.validation.thresholds`. The report's
  config holds the version and all values, so its hash changes with them, and the report also
  states the digest of the thresholds.
- The caller gives gross returns and turnover, never net returns. The report charges the costs
  itself, so every return-based number is net, and it prints the cost assumptions. Forecast
  losses involve no trades and carry no costs.
- Every section lists its raw numbers. A flag is only a summary of them.
- A section without input, or whose method could not compute a value, is ``not_run`` with the
  reason. It is never a pass.
- A study that only compares forecasts (``study = "forecast"``) has no traded returns. Its
  return-based sections are ``not_applicable``, an official status whose list belongs to the
  thresholds version. Each one is shown with its reason, and nothing is computed for it. Such a
  study cannot also give returns.
- Known-answer results are read from the ledger, not supplied. If one failed, the report is
  ``invalid`` as a whole and so is its overall flag.
- Otherwise the overall flag is the worst one of the assessed sections: ``fail``, then
  ``incomplete`` (something was not run), then ``warn``, then ``pass``. ``not_applicable`` is not a
  pass: it is left out, and ``scope_note`` says in words what was not assessed.

Sharpe ratios are per observation.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Annotated, Literal

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, model_validator

from systokardia.core.config import Config
from systokardia.core.errors import ConfigError, DataError
from systokardia.core.hashing import canonical_json, config_hash
from systokardia.core.rng import RunRng
from systokardia.ledger import Hypothesis, Ledger, Registration, RunRecord
from systokardia.validation.bootstrap import BootstrapConfig, stationary_bootstrap
from systokardia.validation.calibration import CalibrationConfig, mincer_zarnowitz
from systokardia.validation.costs import CostModel, FloatArray, TradedReturns, returns_sha256
from systokardia.validation.cpcv import CpcvConfig, CpcvReport
from systokardia.validation.dsr import (
    DsrConfig,
    ReturnMoments,
    TrialCounts,
    deflated_sharpe,
    deflated_sharpe_for_run,
    ledger_trials,
    return_moments,
)
from systokardia.validation.forecast_comparison import DieboldMarianoConfig, diebold_mariano
from systokardia.validation.multiple_testing import CorrectionConfig, correct_p_values
from systokardia.validation.pbo import PboConfig, pbo
from systokardia.validation.results import NotComputable
from systokardia.validation.thresholds import (
    DEFAULT_THRESHOLDS,
    THRESHOLD_VERSIONS,
    Thresholds,
    thresholds,
)
from systokardia.validation.walk_forward import WalkForwardConfig, WalkForwardReport

REPORT_VERSION: Literal[1] = 1
SectionStatus = Literal["pass", "warn", "fail", "not_run", "not_applicable"]
Study = Literal["returns", "forecast"]
Overall = Literal["pass", "warn", "incomplete", "fail", "invalid"]
Validity = Literal["valid", "invalid", "not_established"]
Value = bool | int | FiniteFloat | str | None
SectionKey = Literal[
    "walk_forward",
    "cross_validation",
    "deflated_sharpe",
    "pbo",
    "bootstrap",
    "multiple_testing",
    "baselines",
    "calibration",
    "known_answers",
]
TITLES: dict[SectionKey, str] = {
    "walk_forward": "Walk-forward",
    "cross_validation": "Purged k-fold and CPCV",
    "deflated_sharpe": "Deflated Sharpe ratio",
    "pbo": "Probability of backtest overfitting",
    "bootstrap": "Stationary bootstrap",
    "multiple_testing": "Multiple-testing correction",
    "baselines": "Baseline comparison",
    "calibration": "Forecast calibration",
    "known_answers": "Known-answer tests",
}

# Inputs ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class WalkForwardInput:
    """Returns over all observations, and the folds whose test windows count."""

    returns: TradedReturns
    folds: WalkForwardReport


@dataclass(frozen=True)
class CrossValidationInput:
    """One return series per CPCV path. The purged k-fold series is reported, not rated."""

    plan: CpcvReport
    paths: Sequence[TradedReturns]
    purged_kfold: TradedReturns | None = None


@dataclass(frozen=True)
class ReturnTest:
    """Test of a positive (or, two-sided, nonzero) net Sharpe ratio."""

    returns: TradedReturns
    alternative: Literal["greater", "two-sided"] = "greater"


@dataclass(frozen=True, eq=False)
class ForecastTest:
    """Diebold-Mariano test that the candidate's expected loss is lower (or different)."""

    candidate_loss: npt.ArrayLike
    baseline_loss: npt.ArrayLike
    alternative: Literal["greater", "two-sided"] = "greater"


@dataclass(frozen=True)
class ForecastBaselines:
    """Out-of-sample losses of the candidate forecast and of each baseline."""

    candidate_loss: npt.ArrayLike
    baseline_losses: Mapping[str, npt.ArrayLike]


@dataclass(frozen=True)
class ReturnBaselines:
    """Returns of the candidate strategy and of each baseline. The loss is minus the net return."""

    candidate: TradedReturns
    baselines: Mapping[str, TradedReturns]


@dataclass(frozen=True, eq=False)
class CalibrationInput:
    """Realized values and the candidate's out-of-sample forecasts of them, in time order.

    ``kind`` says what is forecast: a ``variance`` (the weighted regression decides the flag), any
    other ``value`` (the plain regression decides), or a ``probability``, for which the test does
    not apply.
    """

    realized: npt.ArrayLike
    forecast: npt.ArrayLike
    kind: Literal["variance", "value", "probability"]


@dataclass(frozen=True)
class ReportInputs:
    """What the sections are computed from. A section whose input is missing is ``not_run``,
    unless it does not apply to the study.

    ``returns`` is the evaluated run's series, used for the deflated Sharpe ratio and the
    bootstrap. ``trials`` holds every trial of the search, for the PBO.
    """

    returns: TradedReturns | None = None
    walk_forward: WalkForwardInput | None = None
    cross_validation: CrossValidationInput | None = None
    trials: Sequence[TradedReturns] = ()
    tests: Mapping[str, ReturnTest | ForecastTest] = field(default_factory=dict)
    baselines: ForecastBaselines | ReturnBaselines | None = None
    calibration: CalibrationInput | None = None
    known_answer_runs: Sequence[str] = ()


# Configuration --------------------------------------------------------------------------------


class ReportSettings(Config):
    """Caller settings. ``costs`` is required as soon as any section uses returns.

    ``evaluated_test`` names the test that decides the multiple-testing flag; the correction
    itself always covers every test given. ``study`` is ``forecast`` for a study that only compares
    forecasts and has no traded returns.
    """

    study: Study = "returns"
    seed: Annotated[int, Field(ge=0)]
    costs: CostModel | None = None
    dsr: DsrConfig = DsrConfig()
    pbo: PboConfig = PboConfig()
    bootstrap_resamples: Annotated[int, Field(ge=100)] = 2000
    bootstrap_mean_block_length: Annotated[float, Field(ge=1.0)] | None = None
    correction_method: Literal["holm", "benjamini-hochberg"] | None = None
    evaluated_test: str | None = None
    diebold_mariano: DieboldMarianoConfig = DieboldMarianoConfig()
    calibration: CalibrationConfig = CalibrationConfig()


class ReportConfig(ReportSettings):
    """Everything that decides a report besides its data. Its hash identifies the thresholds."""

    version: Literal[1] = REPORT_VERSION
    evaluated_run: str
    thresholds: Thresholds
    walk_forward: WalkForwardConfig | None
    cpcv: CpcvConfig | None

    @model_validator(mode="after")
    def _published_thresholds(self) -> ReportConfig:
        if THRESHOLD_VERSIONS.get(self.thresholds.version) != self.thresholds:
            raise ValueError(
                f"thresholds version {self.thresholds.version} does not match a published "
                "version; changed values need a new version"
            )
        return self


# Report ---------------------------------------------------------------------------------------


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Section(_Model):
    """One section: its flag, the rule and thresholds behind it, and the raw numbers.

    ``table`` holds one row per fold, path, test, baseline or check. ``reason`` is set exactly
    when the section was not run or does not apply.
    """

    key: SectionKey
    title: str
    status: SectionStatus
    reason: str | None = None
    rule: str
    thresholds: dict[str, FiniteFloat]
    numbers: dict[str, Value]
    table: tuple[dict[str, Value], ...] = ()

    @model_validator(mode="after")
    def _reason_when_not_run(self) -> Section:
        if (self.status in ("not_run", "not_applicable")) != (self.reason is not None):
            raise ValueError(
                "a reason is given exactly when a section was not run or not applicable"
            )
        if self.status == "not_applicable" and (self.numbers or self.table):
            raise ValueError("a section that does not apply has no numbers")
        return self


class EvaluatedRun(_Model):
    """The ledger run the report is about."""

    run_id: str
    kind: str
    run_kind: str
    family: str | None
    config_hash: str
    data_hash: str | None
    code_version: str


class TrialSummary(_Model):
    """Counted trials of the family when the evaluated run was recorded, from the ledger."""

    total: int
    exploration: int
    confirmatory: int
    abandoned: int


class RegistrationSummary(_Model):
    """The registration the evaluated run names, and how the report departs from it."""

    registration_id: str
    title: str
    created_at: str
    content_hash: str
    max_trials: int
    post_hoc: bool
    evaluation_passes: int
    hypotheses: tuple[Hypothesis, ...]
    deviations: tuple[str, ...]


class ValidationReport(_Model):
    """The versioned validation report. ``sections`` always has all nine, in a fixed order.

    ``scope_note`` says in words which sections were not assessed because they do not apply.
    """

    version: Literal[1] = REPORT_VERSION
    validity: Validity
    overall: Overall
    scope_note: str | None
    run: EvaluatedRun
    config: ReportConfig
    config_hash: str
    thresholds_version: int
    thresholds_hash: str
    trials: TrialSummary
    registration: RegistrationSummary | None
    returns_hash: str | None
    sections: tuple[Section, ...]

    @model_validator(mode="after")
    def _consistent(self) -> ValidationReport:
        if tuple(s.key for s in self.sections) != tuple(TITLES):
            raise ValueError("a report has all nine sections in order")
        if (self.validity, self.overall) != _verdict(self.sections):
            raise ValueError("validity and overall flag must follow from the sections")
        _check_applicability(self.sections, self.config)
        if self.scope_note != _scope_note(self.sections):
            raise ValueError("the scope note must name the sections that do not apply")
        if (self.thresholds_version, self.thresholds_hash, self.config_hash) != (
            self.config.thresholds.version,
            self.config.thresholds.digest(),
            self.config.digest(),
        ):
            raise ValueError("the stated hashes do not match the config")
        return self

    def section(self, key: SectionKey) -> Section:
        """The section called ``key``."""
        return next(s for s in self.sections if s.key == key)

    def canonical_json(self) -> str:
        """Return the canonical JSON of this report."""
        return canonical_json(self)

    def digest(self) -> str:
        """Return the SHA-256 hex digest of this report."""
        return config_hash(self)


_NO_RETURNS = "the study only compares forecasts and has no traded returns"
_NO_FORECAST = "the study is about traded returns and gives no forecast"
_PROBABILITY = "the test is for point forecasts, and this forecast is a probability"


def _verdict(sections: Sequence[Section]) -> tuple[Validity, Overall]:
    statuses = {s.key: s.status for s in sections}
    checks = statuses["known_answers"]
    if checks == "fail":
        return "invalid", "invalid"
    found = set(statuses.values()) - {"not_applicable"}
    overall: Overall = "pass"
    if "fail" in found:
        overall = "fail"
    elif "not_run" in found:
        overall = "incomplete"
    elif "warn" in found:
        overall = "warn"
    return ("valid" if checks == "pass" else "not_established"), overall


def _check_applicability(sections: Sequence[Section], config: ReportConfig) -> None:
    """Refuse "not applicable" flags that the thresholds version does not provide for."""
    limits = config.thresholds
    found = {s.key for s in sections if s.status == "not_applicable"}
    allowed = set(limits.not_applicable_probability_forecast)
    required: set[str] = set()
    if config.study == "forecast":
        required = set(limits.not_applicable_forecast_study)
    else:
        allowed |= set(limits.not_applicable_return_study)
    if not required <= found or not found <= allowed | required:
        raise ValueError("the sections that do not apply must follow from the study and thresholds")


def _scope_note(sections: Sequence[Section]) -> str | None:
    """The sentence that says what was not assessed, or None if every section applies."""
    reasons: dict[str, list[str]] = {}
    for s in sections:
        if s.status == "not_applicable" and s.reason is not None:
            reasons.setdefault(s.reason, []).append(s.title)
    if not reasons:
        return None
    parts = [
        ("The return sections were not assessed" if reason == _NO_RETURNS else "Not assessed")
        + f" ({', '.join(titles)}): {reason}."
        for reason, titles in reasons.items()
    ]
    parts.append(
        "Not applicable is not a pass; the overall flag covers only the assessed sections."
    )
    return " ".join(parts)


# Sections -------------------------------------------------------------------------------------


class _Builder:
    """Computes the sections of one report."""

    def __init__(self, ledger: Ledger, run: RunRecord, config: ReportConfig) -> None:
        self.ledger = ledger
        self.run = run
        self.config = config
        self.limits = config.thresholds

    def net(self, returns: TradedReturns) -> FloatArray:
        if self.config.costs is None:
            raise ConfigError("returns were given without a cost model; set 'costs'")
        return returns.net(self.config.costs)

    def section(
        self,
        key: SectionKey,
        rule: str,
        limits: Sequence[str],
        status: SectionStatus,
        numbers: dict[str, Value] | None = None,
        table: Sequence[dict[str, Value]] = (),
        reason: str | None = None,
    ) -> Section:
        return Section(
            key=key,
            title=TITLES[key],
            status=status,
            reason=reason,
            rule=rule,
            thresholds={name: float(getattr(self.limits, name)) for name in limits},
            numbers=numbers or {},
            table=tuple(table),
        )

    def not_applicable(self, section: Section, reason: str) -> Section:
        """The same section with its rule and thresholds, but nothing computed."""
        return self.section(
            section.key,
            section.rule,
            tuple(section.thresholds),
            "not_applicable",
            reason=reason,
        )

    def walk_forward(self, given: WalkForwardInput | None) -> Section:
        key: SectionKey = "walk_forward"
        rule = (
            "pass: pooled net mean return above the minimum and share of positive folds above "
            "the minimum share; warn: only one of them; fail: neither"
        )
        limits = ("walk_forward_min_performance", "walk_forward_min_positive_share")
        if given is None:
            return self.section(key, rule, limits, "not_run", reason="no walk-forward returns")
        if len(given.returns) != given.folds.n_observations:
            raise DataError(
                f"walk-forward returns have {len(given.returns)} observations, the folds cover "
                f"{given.folds.n_observations}"
            )
        net = self.net(given.returns)
        tests = [net[f.test_start : f.test_stop] for f in given.folds.folds]
        table: list[dict[str, Value]] = [
            {
                "fold": f.fold,
                "test_start": f.test_start,
                "test_stop": f.test_stop,
                "mean_return": float(x.mean()),
                "sharpe": _sharpe(x),
            }
            for f, x in zip(given.folds.folds, tests, strict=True)
        ]
        pooled = np.concatenate(tests)
        mean = float(pooled.mean())
        positive = sum(float(x.mean()) > 0.0 for x in tests)
        share = positive / len(tests)
        met = (mean > self.limits.walk_forward_min_performance) + (
            share > self.limits.walk_forward_min_positive_share
        )
        status: SectionStatus = "pass" if met == 2 else "warn" if met == 1 else "fail"
        numbers: dict[str, Value] = {
            "pooled_mean_return": mean,
            "pooled_sharpe": _sharpe(pooled),
            "n_tested": int(pooled.size),
            "n_folds": len(tests),
            "n_positive_folds": positive,
            "positive_share": share,
        }
        return self.section(key, rule, limits, status, numbers, table)

    def cross_validation(self, given: CrossValidationInput | None) -> Section:
        key: SectionKey = "cross_validation"
        rule = (
            "pass: the stated quantile of the net Sharpe ratio over CPCV paths is above the "
            "minimum; warn: only the median is; fail: the median is not"
        )
        limits = ("cv_path_quantile", "cv_min_performance")
        if given is None:
            return self.section(key, rule, limits, "not_run", reason="no cross-validation returns")
        plan = given.plan
        if len(given.paths) != len(plan.paths):
            raise DataError(f"{len(given.paths)} path returns for {len(plan.paths)} CPCV paths")
        series = [*given.paths, *([given.purged_kfold] if given.purged_kfold else [])]
        if any(len(x) != plan.n_observations for x in series):
            raise DataError(f"every path must have {plan.n_observations} observations")
        sharpes = [_sharpe(self.net(path)) for path in given.paths]
        table: list[dict[str, Value]] = [{"path": i, "sharpe": s} for i, s in enumerate(sharpes)]
        numbers: dict[str, Value] = {
            "n_paths": len(sharpes),
            "n_splits": len(plan.splits),
            "purged_kfold_sharpe": (
                None if given.purged_kfold is None else _sharpe(self.net(given.purged_kfold))
            ),
        }
        known = [s for s in sharpes if s is not None]
        if len(known) < len(sharpes):
            reason = "a path has constant net returns, so its Sharpe ratio has no value"
            return self.section(key, rule, limits, "not_run", numbers, table, reason)
        low = float(np.quantile(known, self.limits.cv_path_quantile))
        median = float(np.median(known))
        floor = self.limits.cv_min_performance
        status: SectionStatus = "pass" if low > floor else "warn" if median > floor else "fail"
        numbers |= {
            "quantile_sharpe": low,
            "median_sharpe": median,
            "min_sharpe": min(known),
            "max_sharpe": max(known),
        }
        return self.section(key, rule, limits, status, numbers, table)

    def deflated_sharpe(self, returns: TradedReturns | None) -> Section:
        key: SectionKey = "deflated_sharpe"
        rule = "pass: DSR at or above dsr_pass; warn: at or above dsr_warn; fail: below"
        limits = ("dsr_pass", "dsr_warn")
        if returns is None:
            return self.section(key, rule, limits, "not_run", reason="no returns of the run")
        result = deflated_sharpe_for_run(
            self.ledger, self.run.run_id, self.net(returns), self.config.dsr
        )
        if isinstance(result, NotComputable):
            return self.section(key, rule, limits, "not_run", reason=result.reason)
        status: SectionStatus = (
            "pass"
            if result.dsr >= self.limits.dsr_pass
            else "warn"
            if result.dsr >= self.limits.dsr_warn
            else "fail"
        )
        numbers: dict[str, Value] = {
            "dsr": result.dsr,
            "psr_zero": result.psr_zero,
            "sharpe": result.sharpe,
            "benchmark_sharpe": result.benchmark,
            "n_trials": result.trials.n_trials,
            "n_confirmatory": result.trials.n_confirmatory,
            "sharpe_variance": result.trials.sharpe_variance,
            "n_observations": result.n_observations,
            "skewness": result.skewness,
            "kurtosis": result.kurtosis,
            "sharpe_annualized": result.sharpe_annualized,
        }
        return self.section(key, rule, limits, status, numbers)

    def pbo(self, trials: Sequence[TradedReturns]) -> Section:
        key: SectionKey = "pbo"
        rule = "pass: PBO at or below pbo_pass; warn: at or below pbo_warn; fail: above"
        limits = ("pbo_pass", "pbo_warn")
        if not trials:
            return self.section(key, rule, limits, "not_run", reason="no trial returns")
        if len({len(x) for x in trials}) != 1:
            raise DataError("trial returns must all have the same length")
        numbers: dict[str, Value] = {
            "n_trials_given": len(trials),
            "n_trials_in_ledger": self.run.trials,
        }
        result = pbo(np.column_stack([self.net(x) for x in trials]), self.config.pbo)
        if isinstance(result, NotComputable):
            return self.section(key, rule, limits, "not_run", numbers, reason=result.reason)
        status: SectionStatus = (
            "pass"
            if result.pbo <= self.limits.pbo_pass
            else "warn"
            if result.pbo <= self.limits.pbo_warn
            else "fail"
        )
        numbers |= {
            "pbo": result.pbo,
            "median_logit": float(np.median(result.logits)),
            "prob_oos_loss": result.degradation.prob_oos_loss,
            "degradation_slope": result.degradation.slope,
            "n_combinations": result.n_combinations,
            "n_observations": result.n_observations,
            "detail_hash": result.digest(),
        }
        return self.section(key, rule, limits, status, numbers)

    def bootstrap(self, returns: TradedReturns | None) -> Section:
        key: SectionKey = "bootstrap"
        rule = (
            "pass: lower bound of the net Sharpe ratio above zero at the pass confidence; warn: "
            "only at the warn confidence, or fewer than bootstrap_pass_min_observations "
            "observations; fail: neither"
        )
        levels = ("bootstrap_pass_confidence", "bootstrap_warn_confidence")
        limits = (*levels, "bootstrap_pass_min_observations")
        if returns is None:
            return self.section(key, rule, limits, "not_run", reason="no returns of the run")
        net = self.net(returns)
        numbers: dict[str, Value] = {}
        table: list[dict[str, Value]] = []
        flags: list[bool] = []
        for name in levels:
            settings = BootstrapConfig(
                statistic="sharpe",
                confidence=getattr(self.limits, name),
                n_resamples=self.config.bootstrap_resamples,
                mean_block_length=self.config.bootstrap_mean_block_length,
            )
            interval = stationary_bootstrap(net, settings, RunRng(self.config.seed))
            if isinstance(interval, NotComputable):
                return self.section(key, rule, limits, "not_run", reason=interval.reason)
            flags.append(interval.lower > 0.0)
            table.append(
                {
                    "confidence": settings.confidence,
                    "lower": interval.lower,
                    "upper": interval.upper,
                }
            )
            numbers = {
                "sharpe": interval.estimate,
                "n_observations": interval.n_observations,
                "n_resamples": settings.n_resamples,
                "mean_block_length": interval.mean_block_length,
                "block_length_rule": interval.block_length_rule,
                "seed": interval.seed,
            }
        short = net.size < self.limits.bootstrap_pass_min_observations
        measured = [
            (n, share)
            for n, share in self.limits.bootstrap_coverage_95
            if n <= net.size and self.config.bootstrap_mean_block_length is None
        ]
        # The largest measured size not above the sample: longer samples cover a little more.
        at, coverage = measured[-1] if measured else (None, None)
        numbers |= {
            "short_sample": short,
            "empirical_coverage_95": coverage,
            "coverage_measured_at_n": at,
        }
        status: SectionStatus = (
            "fail" if not any(flags) else "pass" if flags[0] and not short else "warn"
        )
        return self.section(key, rule, limits, status, numbers, table)

    def _p_value(self, test: ReturnTest | ForecastTest) -> float | NotComputable:
        two_sided = test.alternative == "two-sided"
        if isinstance(test, ForecastTest):
            result = diebold_mariano(
                test.candidate_loss, test.baseline_loss, self.config.diebold_mariano
            )
            if isinstance(result, NotComputable):
                return result
            return result.p_two_sided if two_sided else result.p_a_better
        single = TrialCounts(n_trials=1, n_statistics=0, sharpe_variance=None)
        # 1 - PSR(0) of the returns is PSR(0) of their negative, which keeps small p-values exact.
        negated = deflated_sharpe(-self.net(test.returns), single, self.config.dsr)
        if isinstance(negated, NotComputable):
            return negated
        p = negated.psr_zero
        return min(1.0, 2.0 * min(p, 1.0 - p)) if two_sided else p

    def multiple_testing(self, tests: Mapping[str, ReturnTest | ForecastTest]) -> Section:
        key: SectionKey = "multiple_testing"
        rule = (
            "for the evaluated test, pass: significant after the correction; warn: only before "
            "it; fail: not significant"
        )
        limits = ("multiple_testing_alpha",)
        if not tests:
            return self.section(key, rule, limits, "not_run", reason="no tests given")
        method, evaluated = self.config.correction_method, self.config.evaluated_test
        if method is None or evaluated not in tests:
            raise ConfigError(
                "tests need a correction_method and an evaluated_test that names one of them"
            )
        p_values: dict[str, float] = {}
        for name in sorted(tests):
            p = self._p_value(tests[name])
            if isinstance(p, NotComputable):
                reason = f"test {name} has no p-value: {p.reason}"
                return self.section(key, rule, limits, "not_run", reason=reason)
            p_values[name] = p
        alpha = self.limits.multiple_testing_alpha
        report = correct_p_values(p_values, CorrectionConfig(method=method, alpha=alpha))
        if isinstance(report, NotComputable):  # pragma: no cover - there is at least one test
            return self.section(key, rule, limits, "not_run", reason=report.reason)
        table: list[dict[str, Value]] = [
            {
                "test": t.name,
                "basis": "net returns" if isinstance(tests[t.name], ReturnTest) else "losses",
                "alternative": tests[t.name].alternative,
                "p_value": t.p_value,
                "adjusted_p_value": t.adjusted_p_value,
                "rejected": t.rejected,
            }
            for t in report.tests
        ]
        chosen = next(t for t in report.tests if t.name == evaluated)
        status: SectionStatus = (
            "pass" if chosen.rejected else "warn" if chosen.p_value <= alpha else "fail"
        )
        numbers: dict[str, Value] = {
            "evaluated_test": evaluated,
            "p_value": chosen.p_value,
            "adjusted_p_value": chosen.adjusted_p_value,
            "method": method,
            "n_tests": report.n_tests,
            "n_rejected": report.n_rejected,
        }
        return self.section(key, rule, limits, status, numbers, table)

    def baselines(self, given: ForecastBaselines | ReturnBaselines | None) -> Section:
        key: SectionKey = "baselines"
        rule = (
            "pass: significantly lower expected loss than every baseline; warn: lower mean loss "
            "than every baseline, not all significant; fail: not lower than some baseline"
        )
        limits = ("baseline_alpha",)
        losses: Mapping[str, npt.ArrayLike]
        if isinstance(given, ReturnBaselines):
            candidate: npt.ArrayLike = -self.net(given.candidate)
            losses = {name: -self.net(x) for name, x in given.baselines.items()}
            basis = "minus net return"
        elif given is not None:
            candidate, losses, basis = given.candidate_loss, given.baseline_losses, "forecast loss"
        if given is None or not losses:
            return self.section(key, rule, limits, "not_run", reason="no baselines given")
        table: list[dict[str, Value]] = []
        for name in sorted(losses):
            result = diebold_mariano(candidate, losses[name], self.config.diebold_mariano)
            if isinstance(result, NotComputable):
                reason = f"comparison with {name}: {result.reason}"
                return self.section(key, rule, limits, "not_run", reason=reason)
            table.append(
                {
                    "baseline": name,
                    "mean_loss_difference": result.mean_difference,
                    "statistic": result.statistic,
                    "p_value": result.p_a_better,
                    "p_two_sided": result.p_two_sided,
                    "lower_loss": result.mean_difference < 0.0,
                    "significant": result.p_a_better <= self.limits.baseline_alpha,
                }
            )
        lower = all(row["lower_loss"] for row in table)
        significant = all(row["significant"] for row in table)
        status: SectionStatus = "fail" if not lower else "pass" if significant else "warn"
        numbers: dict[str, Value] = {
            "loss": basis,
            "candidate_mean_loss": float(np.mean(np.asarray(candidate, dtype=np.float64))),
            "n_observations": int(np.size(candidate)),
            "n_baselines": len(table),
            "n_beaten": sum(bool(row["lower_loss"]) for row in table),
            "n_beaten_significantly": sum(bool(row["significant"]) for row in table),
        }
        return self.section(key, rule, limits, status, numbers, table)

    def calibration(self, given: CalibrationInput | None, *, has_forecasts: bool) -> Section:
        key: SectionKey = "calibration"
        rule = (
            "joint test of intercept 0 and slope 1; pass: p-value at or above calibration_pass_p; "
            "warn: at or above calibration_warn_p; fail: below. On a short sample a high p-value "
            "can also mean too little data to tell, so read the standard errors"
        )
        limits = ("calibration_pass_p", "calibration_warn_p")
        if given is None:
            if has_forecasts:
                return self.section(key, rule, limits, "not_run", reason="no point forecasts given")
            return self.section(key, rule, limits, "not_applicable", reason=_NO_FORECAST)
        if given.kind == "probability":
            return self.section(key, rule, limits, "not_applicable", reason=_PROBABILITY)
        settings = self.config.calibration
        decisive: Literal["level", "weighted"] = "weighted" if given.kind == "variance" else "level"
        chosen = mincer_zarnowitz(given.realized, given.forecast, settings, weighting=decisive)
        if isinstance(chosen, NotComputable):
            return self.section(key, rule, limits, "not_run", reason=chosen.reason)
        results = [chosen]
        if decisive == "weighted":
            plain = mincer_zarnowitz(given.realized, given.forecast, settings, weighting="level")
            if not isinstance(plain, NotComputable):
                results.append(plain)
        table: list[dict[str, Value]] = [
            {
                "regression": r.weighting,
                "decides": r is chosen,
                "intercept": r.intercept,
                "se_intercept": r.se_intercept,
                "slope": r.slope,
                "se_slope": r.se_slope,
                "wald": r.wald,
                "p_value": r.p_value,
            }
            for r in results
        ]
        numbers: dict[str, Value] = {
            "p_value": chosen.p_value,
            "intercept": chosen.intercept,
            "se_intercept": chosen.se_intercept,
            "slope": chosen.slope,
            "se_slope": chosen.se_slope,
            "regression": chosen.weighting,
            "forecast_kind": given.kind,
            "horizon": settings.horizon,
            "lags": chosen.lags,
            "n_observations": chosen.n_observations,
        }
        status: SectionStatus = (
            "pass"
            if chosen.p_value >= self.limits.calibration_pass_p
            else "warn"
            if chosen.p_value >= self.limits.calibration_warn_p
            else "fail"
        )
        return self.section(key, rule, limits, status, numbers, table)

    def known_answers(self, run_ids: Sequence[str]) -> Section:
        key: SectionKey = "known_answers"
        rule = "pass: every check passed; fail: any check failed, which makes the report invalid"
        if not run_ids:
            return self.section(key, rule, (), "not_run", reason="no known-answer runs given")
        table: list[dict[str, Value]] = []
        for run_id in sorted(set(run_ids)):
            record = self.ledger.get(run_id)
            passed = record.metrics.get("passed")
            if record.run_kind != "known_answer" or not isinstance(passed, bool):
                raise DataError(
                    f"run {run_id} is not a known_answer run with a true or false 'passed' metric"
                )
            table.append(
                {
                    "run_id": run_id,
                    "check": record.kind,
                    "family": record.family,
                    "code_version": record.code_version,
                    "passed": passed,
                }
            )
        failed = sum(not row["passed"] for row in table)
        numbers: dict[str, Value] = {"n_checks": len(table), "n_failed": failed}
        return self.section(key, rule, (), "fail" if failed else "pass", numbers, table)


def _sharpe(net: FloatArray) -> float | None:
    moments = return_moments(net)
    return moments.sharpe if isinstance(moments, ReturnMoments) else None


def _refuse_returns(run: RunRecord, inputs: ReportInputs) -> None:
    """A study that only compares forecasts must not have traded returns anywhere."""
    given = {
        "returns": inputs.returns is not None,
        "walk_forward": inputs.walk_forward is not None,
        "cross_validation": inputs.cross_validation is not None,
        "trials": bool(inputs.trials),
        "tests": any(isinstance(t, ReturnTest) for t in inputs.tests.values()),
        "baselines": isinstance(inputs.baselines, ReturnBaselines),
    }
    names = [name for name, found in given.items() if found]
    if names:
        raise ConfigError(
            f"a forecast study has no traded returns, but {', '.join(names)} use them; set study "
            "to 'returns' so that the return sections are assessed"
        )
    if run.returns_hash is not None:
        raise DataError(
            f"run {run.run_id} recorded a returns hash, so it has returns to assess and is not a "
            "forecast study"
        )


def _trials(ledger: Ledger, run: RunRecord) -> TrialSummary:
    ledger_trials(ledger, run.run_id)  # refuses a run that is not a trial
    kinds = [
        r.run_kind
        for r in ledger.list_runs()
        if r.counted
        and r.family == run.family
        and r.trial_index is not None
        and r.trial_index <= run.trials
    ]
    return TrialSummary(
        total=run.trials,
        exploration=kinds.count("exploration"),
        confirmatory=kinds.count("confirmatory"),
        abandoned=kinds.count("abandoned"),
    )


def _registration(
    ledger: Ledger, run: RunRecord, config: ReportConfig, tests: Mapping[str, object]
) -> RegistrationSummary | None:
    if run.registration_id is None:
        return None
    r: Registration = ledger.get_registration(run.registration_id)
    summary = next(s for s in ledger.family_summaries() if s.family_id == r.family)
    deviations: list[str] = []
    alpha = config.thresholds.multiple_testing_alpha
    if r.analysis.alpha != alpha:
        deviations.append(f"alpha is {alpha}, registered {r.analysis.alpha}")
    if tests and r.analysis.multiple_testing != config.correction_method:
        deviations.append(
            f"correction method is {config.correction_method}, registered "
            f"{r.analysis.multiple_testing}"
        )
    return RegistrationSummary(
        registration_id=r.registration_id,
        title=r.title,
        created_at=r.created_at,
        content_hash=r.content_hash,
        max_trials=r.max_trials,
        post_hoc=r.post_hoc,
        evaluation_passes=summary.evaluation_passes,
        hypotheses=r.hypotheses,
        deviations=tuple(deviations),
    )


def validation_report(
    ledger: Ledger,
    run_id: str,
    inputs: ReportInputs,
    settings: ReportSettings,
    *,
    thresholds_version: int = DEFAULT_THRESHOLDS,
) -> ValidationReport:
    """Build the validation report of a recorded trial. The ledger is only read.

    Raises:
        LedgerError: if a named run does not exist.
        DataError: if the run is not a trial, inputs do not fit together, or the net returns do
            not match the statistic or returns hash the run recorded.
        ConfigError: if returns come without costs or in a forecast study, tests without a
            correction, or the thresholds version does not exist.
    """
    run = ledger.get(run_id)
    trials = _trials(ledger, run)
    config = ReportConfig(
        **{name: getattr(settings, name) for name in ReportSettings.model_fields},
        evaluated_run=run_id,
        thresholds=thresholds(thresholds_version),
        walk_forward=inputs.walk_forward.folds.config if inputs.walk_forward else None,
        cpcv=inputs.cross_validation.plan.config if inputs.cross_validation else None,
    )
    if config.study == "forecast":
        _refuse_returns(run, inputs)
    has_forecasts = (
        config.study == "forecast"
        or isinstance(inputs.baselines, ForecastBaselines)
        or any(isinstance(t, ForecastTest) for t in inputs.tests.values())
    )
    builder = _Builder(ledger, run, config)
    net_hash = None if inputs.returns is None else returns_sha256(builder.net(inputs.returns))
    if net_hash is not None and run.returns_hash not in (None, net_hash):
        raise DataError(
            f"run {run_id} recorded returns hash {run.returns_hash}, the net returns given here "
            f"have {net_hash}; the ledger must hold the hash of returns after the same costs"
        )
    sections: tuple[Section, ...] = (
        builder.walk_forward(inputs.walk_forward),
        builder.cross_validation(inputs.cross_validation),
        builder.deflated_sharpe(inputs.returns),
        builder.pbo(inputs.trials),
        builder.bootstrap(inputs.returns),
        builder.multiple_testing(inputs.tests),
        builder.baselines(inputs.baselines),
        builder.calibration(inputs.calibration, has_forecasts=has_forecasts),
        builder.known_answers(inputs.known_answer_runs),
    )
    if config.study == "forecast":
        without = config.thresholds.not_applicable_forecast_study
        sections = tuple(
            builder.not_applicable(s, _NO_RETURNS) if s.key in without else s for s in sections
        )
    validity, overall = _verdict(sections)
    return ValidationReport(
        validity=validity,
        overall=overall,
        scope_note=_scope_note(sections),
        run=EvaluatedRun(
            **{name: getattr(run, name) for name in EvaluatedRun.model_fields},
        ),
        config=config,
        config_hash=config.digest(),
        thresholds_version=config.thresholds.version,
        thresholds_hash=config.thresholds.digest(),
        trials=trials,
        registration=_registration(ledger, run, config, inputs.tests),
        returns_hash=net_hash,
        sections=sections,
    )
