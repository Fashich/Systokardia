"""Known-answer checks of the validation harness (goal G1, methodology "Known-answer tests").

Every check draws synthetic data whose truth is fixed by construction, runs a validation method
on them the way the validation report does, and compares a rate or a mean with the value the
method should give. Returns are independent normal, from
:func:`systokardia.data.synthetic.zero_edge_returns`; a planted edge adds a constant mean, so the
true per-observation Sharpe ratio is known.

Checks (kind ``validation-<name>``, family ``ka-validation``):

- ``single``: one strategy per replication, so ``N = 1`` for the deflated Sharpe ratio (DSR).
- ``selection``: the best of ``n_trials`` strategies, with and without deflation.
- ``pbo``: the probability of backtest overfitting of ``n_trials`` strategies.
- ``correction``: Holm and Benjamini-Hochberg on ``n_trials`` independent return tests.
- ``bootstrap``: the stationary bootstrap interval of the Sharpe ratio.
- ``calibration``: the Mincer-Zarnowitz test on variance forecasts that are exactly right, too
  high by a constant (slope still 1), or too flat (mean still right).

Every check has its own random streams, so no two checks see the same returns.

Tolerances. With ``tail`` the probability that a correct method is rejected by one measurement:

- ``near``: the count must lie in the central ``1 - tail`` range of a binomial distribution with
  the expected rate. A known shortfall of the method widens the range on the low side: the lower
  bound then comes from the expected rate minus the shortfall. A known excess does the same on the
  high side.
- ``at_most`` and ``at_least``: the data must reject, at level ``tail``, that the true rate is on
  the wrong side of the bound. An ``at_least`` that passes therefore supports the stated power.
- ``mean_near``: for quantities that are not yes or no, the mean over replications must lie within
  the normal ``1 - tail`` range around the expected value, with the observed standard error.

Runs are recorded with run kind ``known_answer``, never count as trials, and can be re-executed
by ``ledger verify``. They are test evidence and are never published (ADR 0009 decision 6).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from datetime import datetime
from statistics import NormalDist
from typing import Annotated, Any, Literal, Self

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy.special import bdtr, bdtrc  # type: ignore[import-untyped]

from systokardia.core.config import Config
from systokardia.core.errors import ConfigError
from systokardia.core.rng import RunRng
from systokardia.data.synthetic import zero_edge_returns
from systokardia.ledger import Ledger, RunInput, RunRecord
from systokardia.ledger.models import Metric
from systokardia.runs.registry import RunContext, Runner, RunOutput
from systokardia.validation import (
    BootstrapConfig,
    CalibrationConfig,
    CorrectionConfig,
    DeflatedSharpe,
    DsrConfig,
    NotComputable,
    PboConfig,
    TrialCounts,
    correct_p_values,
    deflated_sharpe,
    mincer_zarnowitz,
    pbo,
    stationary_bootstrap,
)

FAMILY = "ka-validation"
KIND_PREFIX = "validation-"
FloatArray = npt.NDArray[np.float64]
Rule = Literal["near", "at_most", "at_least", "mean_near"]
_Rate = Annotated[float, Field(gt=0.0, lt=1.0)]


class CheckConfig(Config):
    """Sizes and tolerances of one check."""

    version: Literal[1] = 1
    n_replications: Annotated[int, Field(ge=2)]
    n_obs: Annotated[int, Field(ge=20)] = 250
    alpha: _Rate = 0.05
    min_power: _Rate = 0.80
    tail: _Rate = 0.001


class ReturnCheckConfig(CheckConfig):
    """A check on returns with a planted edge. ``sharpe`` is per observation."""

    sigma: Annotated[float, Field(gt=0.0)] = 0.01
    sharpe: Annotated[float, Field(gt=0.0)]


class SingleConfig(ReturnCheckConfig):
    """One strategy per replication."""


class SelectionConfig(ReturnCheckConfig):
    """The best of ``n_trials`` strategies per replication."""

    n_trials: Annotated[int, Field(ge=2)]


class PboCheckConfig(ReturnCheckConfig):
    """PBO of ``n_trials`` strategies. An even number makes the expected value one half."""

    n_trials: Annotated[int, Field(ge=2, multiple_of=2)]
    n_blocks: Annotated[int, Field(ge=2)]
    max_pbo: _Rate = 0.05


class CorrectionCheckConfig(ReturnCheckConfig):
    """``n_trials`` independent tests, ``n_planted`` of them with the planted edge."""

    n_trials: Annotated[int, Field(ge=2)]
    n_planted: Annotated[int, Field(ge=1)]

    @model_validator(mode="after")
    def _some_without_edge(self) -> Self:
        if self.n_planted >= self.n_trials:
            raise ValueError("n_planted must be below n_trials")
        return self


class BootstrapCheckConfig(ReturnCheckConfig):
    """Two-sided Sharpe ratio intervals with confidence ``1 - alpha``.

    ``max_shortfall`` is how far the coverage may stay below the confidence level. The stationary
    bootstrap covers less than its nominal level on short series (docs/METHODOLOGY.md), so an
    exact nominal rate would be the wrong known answer.
    """

    n_resamples: Annotated[int, Field(ge=100)]
    max_shortfall: Annotated[float, Field(ge=0.0, lt=0.5)]


class CalibrationCheckConfig(CheckConfig):
    """Variance forecasts whose calibration is known.

    The log variance follows an AR(1) process with coefficient ``persistence`` and standard
    deviation ``log_sd``. The realized value is the variance times the mean of ``horizon``
    overlapping squared standard normal draws, so its expected value is the variance and errors
    ``horizon - 1`` steps apart are correlated. ``shift`` is the constant added by the biased
    forecast, as a share of the mean variance. ``flatness`` is the share of the variation around
    the mean that the tilted forecast keeps. ``max_excess`` is how far the false-alarm rate may
    lie above ``alpha``; the test rejects slightly too often (docs/METHODOLOGY.md).
    """

    horizon: Annotated[int, Field(ge=1)]
    persistence: Annotated[float, Field(ge=0.0, lt=1.0)] = 0.9
    log_sd: Annotated[float, Field(gt=0.0)] = 0.5
    shift: Annotated[float, Field(gt=0.0)]
    flatness: _Rate
    max_excess: Annotated[float, Field(ge=0.0, lt=0.5)]


class Measurement(BaseModel):
    """One measured rate or mean, the value it is compared with, and the outcome.

    ``lower`` and ``upper`` bound the accepted values of ``observed``; ``None`` is no bound.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    rule: Rule
    observed: float
    n: int
    expected: float
    lower: float | None
    upper: float | None
    passed: bool

    def describe(self) -> str:
        """One line that says what was measured, what was accepted, and the outcome."""
        low = "-inf" if self.lower is None else f"{self.lower:.4f}"
        high = "inf" if self.upper is None else f"{self.upper:.4f}"
        verdict = "within" if self.passed else "OUTSIDE"
        return (
            f"{self.name}: observed {self.observed:.4f} over {self.n} replications is {verdict} "
            f"[{low}, {high}] (rule {self.rule}, expected {self.expected:.4f})"
        )


def measure_rate(
    name: str,
    rule: Rule,
    hits: Sequence[bool],
    p: float,
    tail: float,
    *,
    shortfall: float = 0.0,
    excess: float = 0.0,
) -> Measurement:
    """Compare the share of ``hits`` with the rate ``p`` by ``near``, ``at_most`` or ``at_least``.

    ``shortfall`` and ``excess`` apply to ``near`` only: the true rate may lie in
    ``[p - shortfall, p + excess]``.

    Raises:
        ConfigError: if there are no replications, or too few for the rule to ever pass.
    """
    n = len(hits)
    if n < 1:
        raise ConfigError(f"{name}: no replications")
    counts = np.arange(n + 1, dtype=np.float64)
    # P(X <= k) and P(X >= k) for X binomial(n, p).
    below = np.asarray(bdtr(counts, n, p))
    above = np.concatenate([[1.0], np.asarray(bdtrc(counts[:-1], n, p))])
    if rule == "near":
        low_tail = np.asarray(bdtr(counts, n, p - shortfall))
        high_tail = np.concatenate([[1.0], np.asarray(bdtrc(counts[:-1], n, p + excess))])
        accepted = (low_tail > tail / 2.0) & (high_tail > tail / 2.0)
    elif rule == "at_most":
        accepted = below <= tail
    elif rule == "at_least":
        accepted = above <= tail
    else:
        raise ConfigError(f"{name}: rule {rule} is not a rule for rates")
    allowed = np.flatnonzero(accepted)
    if allowed.size == 0:
        raise ConfigError(f"{name}: {n} replications are too few for rule {rule} at {p}")
    count = sum(map(bool, hits))
    return Measurement(
        name=name,
        rule=rule,
        observed=count / n,
        n=n,
        expected=p,
        lower=None if rule == "at_most" else int(allowed[0]) / n,
        upper=None if rule == "at_least" else int(allowed[-1]) / n,
        passed=bool(accepted[count]),
    )


def measure_mean(name: str, values: Sequence[float], expected: float, tail: float) -> Measurement:
    """Compare the mean of ``values`` with ``expected``, using the observed standard error.

    Raises:
        ConfigError: if there are fewer than two replications.
    """
    x = np.asarray(values, dtype=np.float64)
    if x.size < 2:
        raise ConfigError(f"{name}: a mean needs at least 2 replications, got {x.size}")
    observed = float(x.mean())
    margin = NormalDist().inv_cdf(1.0 - tail / 2.0) * float(x.std(ddof=1)) / math.sqrt(x.size)
    return Measurement(
        name=name,
        rule="mean_near",
        observed=observed,
        n=int(x.size),
        expected=expected,
        lower=expected - margin,
        upper=expected + margin,
        passed=abs(observed - expected) <= margin,
    )


def _need[T](value: T | NotComputable) -> T:
    if isinstance(value, NotComputable):
        raise ConfigError(
            f"a known-answer check met a value that is not computable: {value.reason}"
        )
    return value


def _draw(config: ReturnCheckConfig, columns: int, rng: np.random.Generator) -> FloatArray:
    return zero_edge_returns(config.n_obs, columns, config.sigma, rng)


def _deflated(returns: FloatArray, trials: TrialCounts) -> DeflatedSharpe:
    return _need(deflated_sharpe(returns, trials, DsrConfig()))


_ONE_TRIAL = TrialCounts(n_trials=1, n_statistics=1, sharpe_variance=None)


def _single(config: SingleConfig, rng: RunRng) -> list[Measurement]:
    level = 1.0 - config.alpha
    rates: dict[str, list[bool]] = {}
    for name, edge in (("zero", 0.0), ("planted", config.sharpe * config.sigma)):
        draws = rng.generator(f"single.{name}")
        rates[name] = [
            _deflated(_draw(config, 1, draws)[:, 0] + edge, _ONE_TRIAL).dsr >= level
            for _ in range(config.n_replications)
        ]
    return [
        measure_rate("zero_edge_dsr_rate", "near", rates["zero"], config.alpha, config.tail),
        measure_rate(
            "planted_edge_dsr_power", "at_least", rates["planted"], config.min_power, config.tail
        ),
    ]


def _family(returns: FloatArray) -> tuple[FloatArray, TrialCounts]:
    """The trial with the best Sharpe ratio, and the counts a ledger would give for the family."""
    sharpe = returns.mean(axis=0) / returns.std(axis=0, ddof=1)
    n = int(sharpe.size)
    counts = TrialCounts(n_trials=n, n_statistics=n, sharpe_variance=float(sharpe.var(ddof=1)))
    best: FloatArray = returns[:, int(sharpe.argmax())]
    return best, counts


def _selection(config: SelectionConfig, rng: RunRng) -> list[Measurement]:
    level = 1.0 - config.alpha
    raw: list[bool] = []
    deflated: list[bool] = []
    draws = rng.generator("selection.zero")
    for _ in range(config.n_replications):
        result = _deflated(*_family(_draw(config, config.n_trials, draws)))
        raw.append(result.psr_zero >= level)
        deflated.append(result.dsr >= level)
    detected: list[bool] = []
    draws = rng.generator("selection.planted")
    for _ in range(config.n_replications):
        returns = _draw(config, config.n_trials, draws)
        returns[:, 0] += config.sharpe * config.sigma
        best, counts = _family(returns)
        # A detection counts only when the selected strategy is the one with the edge.
        chosen = bool(np.array_equal(best, returns[:, 0]))
        detected.append(chosen and _deflated(best, counts).dsr >= level)
    any_of = 1.0 - (1.0 - config.alpha) ** config.n_trials
    return [
        measure_rate("best_of_zero_edge_undeflated_rate", "near", raw, any_of, config.tail),
        measure_rate("best_of_zero_edge_dsr_rate", "at_most", deflated, config.alpha, config.tail),
        measure_rate("planted_edge_dsr_power", "at_least", detected, config.min_power, config.tail),
    ]


def _pbo(config: PboCheckConfig, rng: RunRng) -> list[Measurement]:
    settings = PboConfig(n_blocks=config.n_blocks)
    draws = rng.generator("pbo.zero")
    zero = [
        _need(pbo(_draw(config, config.n_trials, draws), settings)).pbo
        for _ in range(config.n_replications)
    ]
    draws = rng.generator("pbo.planted")
    low: list[bool] = []
    for _ in range(config.n_replications):
        returns = _draw(config, config.n_trials, draws)
        returns[:, 0] += config.sharpe * config.sigma
        low.append(_need(pbo(returns, settings)).pbo <= config.max_pbo)
    return [
        measure_mean("zero_edge_mean_pbo", zero, 0.5, config.tail),
        measure_rate("planted_edge_low_pbo_rate", "at_least", low, config.min_power, config.tail),
    ]


def _correction(config: CorrectionCheckConfig, rng: RunRng) -> list[Measurement]:
    m = config.n_trials
    holm = CorrectionConfig(method="holm", alpha=config.alpha)
    bh = CorrectionConfig(method="benjamini-hochberg", alpha=config.alpha)

    def p_values(returns: FloatArray) -> dict[str, float]:
        # PSR(0) of the negated returns is the p-value 1 - PSR(0) that the report uses.
        return {f"t{i:03d}": _deflated(-returns[:, i], _ONE_TRIAL).psr_zero for i in range(m)}

    draws = rng.generator("correction.zero")
    false_holm: list[bool] = []
    uncorrected: list[bool] = []
    for _ in range(config.n_replications):
        p = p_values(_draw(config, m, draws))
        uncorrected.append(min(p.values()) <= config.alpha)
        false_holm.append(_need(correct_p_values(p, holm)).n_rejected > 0)

    draws = rng.generator("correction.planted")
    planted = {f"t{i:03d}" for i in range(config.n_planted)}
    false_share: list[float] = []
    found: list[bool] = []
    for _ in range(config.n_replications):
        returns = _draw(config, m, draws)
        returns[:, : config.n_planted] += config.sharpe * config.sigma
        p = p_values(returns)
        rejected = {t.name for t in _need(correct_p_values(p, bh)).tests if t.rejected}
        false_share.append(len(rejected - planted) / max(1, len(rejected)))
        strict = {t.name for t in _need(correct_p_values(p, holm)).tests if t.rejected}
        # One planted test per replication keeps the counted events independent.
        found.append("t000" in strict)
    return [
        measure_rate(
            "zero_edge_any_uncorrected_rate",
            "near",
            uncorrected,
            1.0 - (1.0 - config.alpha) ** m,
            config.tail,
        ),
        measure_rate(
            "zero_edge_any_holm_rate",
            "near",
            false_holm,
            1.0 - (1.0 - config.alpha / m) ** m,
            config.tail,
        ),
        measure_mean(
            "mixed_bh_false_discovery_share",
            false_share,
            config.alpha * (m - config.n_planted) / m,
            config.tail,
        ),
        measure_rate("planted_edge_holm_power", "at_least", found, config.min_power, config.tail),
    ]


def _bootstrap(config: BootstrapCheckConfig, rng: RunRng) -> list[Measurement]:
    settings = BootstrapConfig(
        statistic="sharpe", confidence=1.0 - config.alpha, n_resamples=config.n_resamples
    )
    covered: list[bool] = []
    detected: list[bool] = []
    zero, planted = rng.generator("bootstrap.zero"), rng.generator("bootstrap.planted")
    for i in range(config.n_replications):
        x = _draw(config, 1, zero)[:, 0]
        interval = _need(stationary_bootstrap(x, settings, rng, f"bootstrap.resample-zero-{i}"))
        covered.append(interval.lower <= 0.0 <= interval.upper)
        y = _draw(config, 1, planted)[:, 0] + config.sharpe * config.sigma
        interval = _need(stationary_bootstrap(y, settings, rng, f"bootstrap.resample-planted-{i}"))
        detected.append(interval.lower > 0.0)
    return [
        measure_rate(
            "zero_edge_coverage",
            "near",
            covered,
            1.0 - config.alpha,
            config.tail,
            shortfall=config.max_shortfall,
        ),
        measure_rate(
            "planted_edge_interval_power", "at_least", detected, config.min_power, config.tail
        ),
    ]


def _variance_forecasts(
    config: CalibrationCheckConfig, rng: np.random.Generator
) -> tuple[FloatArray, FloatArray]:
    """Realized values and the exactly calibrated forecast of each."""
    n, h, phi = config.n_obs, config.horizon, config.persistence
    first, *shocks = rng.standard_normal(n).tolist()
    scale = math.sqrt(1.0 - phi**2)
    state = [first]
    for shock in shocks:
        state.append(phi * state[-1] + scale * shock)
    # Daily variances near 1e-4, the size of real ones, so that scaling problems would show.
    variance: FloatArray = 1e-4 * np.exp(config.log_sd * np.array(state))
    squares = rng.standard_normal(n + h - 1) ** 2
    return variance * np.convolve(squares, np.ones(h) / h, mode="valid"), variance


def _calibration(config: CalibrationCheckConfig, rng: RunRng) -> list[Measurement]:
    settings = CalibrationConfig(horizon=config.horizon)
    weightings: tuple[Literal["weighted", "level"], ...] = ("weighted", "level")
    mean = 1e-4 * math.exp(config.log_sd**2 / 2.0)
    forecasts: dict[str, Callable[[FloatArray], FloatArray]] = {
        "calibrated": lambda f: f,
        "shifted": lambda f: f + config.shift * mean,
        "tilted": lambda f: mean + config.flatness * (f - mean),
    }
    found: list[Measurement] = []
    for name, change in forecasts.items():
        draws = rng.generator(f"calibration.{name}")
        rejected: dict[str, list[bool]] = {w: [] for w in weightings}
        for _ in range(config.n_replications):
            realized, true = _variance_forecasts(config, draws)
            for w in weightings:
                result = _need(mincer_zarnowitz(realized, change(true), settings, weighting=w))
                rejected[w].append(result.p_value < config.alpha)
        for w in weightings:
            if name == "calibrated":
                found.append(
                    measure_rate(
                        f"calibrated_{w}_rejection_rate",
                        "near",
                        rejected[w],
                        config.alpha,
                        config.tail,
                        excess=config.max_excess,
                    )
                )
            else:
                found.append(
                    measure_rate(
                        f"{name}_{w}_power", "at_least", rejected[w], config.min_power, config.tail
                    )
                )
    return found


_CHECKS: dict[type[CheckConfig], tuple[str, Callable[[Any, RunRng], list[Measurement]]]] = {
    SingleConfig: ("single", _single),
    SelectionConfig: ("selection", _selection),
    PboCheckConfig: ("pbo", _pbo),
    CorrectionCheckConfig: ("correction", _correction),
    BootstrapCheckConfig: ("bootstrap", _bootstrap),
    CalibrationCheckConfig: ("calibration", _calibration),
}


def measurements(config: CheckConfig, seed: int) -> tuple[Measurement, ...]:
    """Run the check that ``config`` describes.

    Raises:
        ConfigError: if there is no check for this configuration type, or the sizes do not allow
            the check to pass.
    """
    if type(config) not in _CHECKS:
        raise ConfigError(f"no validation check for {type(config).__name__}")
    return tuple(_CHECKS[type(config)][1](config, RunRng(seed)))


def _output(found: Sequence[Measurement]) -> RunOutput:
    metrics: dict[str, Metric] = {m.name: m.observed for m in found}
    metrics["passed"] = all(m.passed for m in found)
    return RunOutput(
        result={"measurements": [m.model_dump(mode="json") for m in found]}, metrics=metrics
    )


def _runner(config_type: type[CheckConfig]) -> Runner:
    def run(context: RunContext) -> RunOutput:
        return _output(measurements(config_type.model_validate(context.config), context.seed))

    return run


#: Runners by run kind, for the default registry.
VALIDATION_RUNNERS: dict[str, Runner] = {
    KIND_PREFIX + name: _runner(config_type) for config_type, (name, _) in _CHECKS.items()
}


def record_validation_check(
    ledger: Ledger, config: CheckConfig, *, seed: int, now: datetime | None = None
) -> tuple[RunRecord, tuple[Measurement, ...]]:
    """Run a check and record it as a ``known_answer`` run, whether it passed or not."""
    found = measurements(config, seed)
    output = _output(found)
    record = ledger.append(
        RunInput(
            kind=KIND_PREFIX + _CHECKS[type(config)][0],
            run_kind="known_answer",
            config=config,
            seed=seed,
            family=FAMILY,
            result=output.result,
            metrics=output.metrics,
        ),
        now=now,
    )
    return record, found


#: The published sizes. Together they are the known-answer suite of the validation harness.
SUITE: tuple[CheckConfig, ...] = (
    SingleConfig(n_replications=4000, sharpe=0.2),
    SelectionConfig(n_replications=1000, n_obs=500, sharpe=0.3, n_trials=20),
    PboCheckConfig(n_replications=300, n_obs=500, sharpe=0.3, n_trials=20, n_blocks=8),
    CorrectionCheckConfig(n_replications=1000, n_obs=500, sharpe=0.25, n_trials=20, n_planted=5),
    BootstrapCheckConfig(n_replications=1000, sharpe=0.25, n_resamples=500, max_shortfall=0.02),
    *(
        CalibrationCheckConfig(
            n_replications=1000, n_obs=1000, horizon=h, shift=0.4, flatness=0.4, max_excess=0.015
        )
        for h in (1, 5)
    ),
)
