"""Deflated Sharpe ratio (FR-V3), after Bailey and Lopez de Prado (2014).

Units: every Sharpe ratio here is per observation, never annualized: mean over sample standard
deviation (``ddof = 1``) of the return series at its own observation frequency. The trial
statistics read from the ledger must be the same quantity at the same frequency; mixing
annualized and per-observation values is the classic error this module guards against.
``periods_per_year`` only adds annualized copies (times ``sqrt(periods_per_year)``) to the
result for reading; no probability uses them.

Probabilistic Sharpe ratio against a benchmark ``SR*``, for ``T`` observations, skewness
``g3`` and kurtosis ``g4`` (raw, 3 for a normal series)::

    PSR(SR*) = Phi((SR - SR*) * sqrt(T - 1) / sqrt(1 - g3 * SR + (g4 - 1) / 4 * SR ** 2))

Expected maximum Sharpe ratio of ``N`` trials whose Sharpe ratios have variance ``V``, with
the Euler-Mascheroni constant ``gamma`` (zero for ``N = 1``)::

    SR0 = sqrt(V) * ((1 - gamma) * Phi^-1(1 - 1 / N) + gamma * Phi^-1(1 - 1 / (N * e)))

The deflated Sharpe ratio is ``PSR(SR0)``: the probability that the true Sharpe ratio exceeds
the best one expected from ``N`` trials of no skill.

``N`` follows ADR 0006 section 5: all counted trials of the family when the evaluated run was
recorded (exploration, confirmatory and abandoned), which overstates the number of independent
trials and so errs on the strict side. The confirmatory-only count is reported as well. ``V`` is
the sample variance (``ddof = 1``) of the stored trial statistics of those trials.

Skewness and kurtosis are the plain moment ratios ``m3 / m2 ** 1.5`` and ``m4 / m2 ** 2`` with
central moments ``m_k`` averaged over ``T`` (no small-sample correction).

Not computable: fewer than ``min_observations`` returns, a constant series, ``N > 1`` with fewer
than two trial statistics, or a non-positive variance term under the square root. With sample
moments that term is at least ``(1 - g3 * SR / 2) ** 2`` (because ``g4 >= g3 ** 2 + 1``), so the
last case needs moments that no sample produces; it is checked anyway.
"""

from __future__ import annotations

import math
from statistics import NormalDist
from typing import Annotated, Literal

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, Field

from systokardia.core.config import Config
from systokardia.core.errors import ConfigError, DataError
from systokardia.core.hashing import canonical_json, config_hash
from systokardia.ledger import Ledger
from systokardia.validation.results import NotComputable

REPORT_VERSION: Literal[1] = 1
#: The Euler-Mascheroni constant.
EULER_GAMMA = 0.5772156649015329
#: Relative tolerance when comparing a run's stored statistic with its returns.
STATISTIC_RTOL = 1e-9
_NORMAL = NormalDist()


class DsrConfig(Config):
    """Minimum sample and, for reading only, the observation frequency."""

    min_observations: Annotated[int, Field(ge=3)] = 20
    periods_per_year: Annotated[int, Field(ge=1)] | None = None


class ReturnMoments(BaseModel):
    """Per-observation Sharpe ratio, skewness and raw kurtosis of a return series."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    n_observations: int
    sharpe: float
    skewness: float
    kurtosis: float


class TrialCounts(BaseModel):
    """The trials behind the benchmark: ``N``, the confirmatory part and the Sharpe variance."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    family: str | None = None
    run_id: str | None = None
    n_trials: Annotated[int, Field(ge=1)]
    n_confirmatory: Annotated[int, Field(ge=0)] | None = None
    n_statistics: Annotated[int, Field(ge=0)]
    sharpe_variance: Annotated[float, Field(ge=0.0, allow_inf_nan=False)] | None


class DeflatedSharpe(BaseModel):
    """A deflated Sharpe ratio with its inputs. Sharpe ratios are per observation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    version: Literal[1] = REPORT_VERSION
    config: DsrConfig
    trials: TrialCounts
    n_observations: int
    sharpe: float
    skewness: float
    kurtosis: float
    benchmark: float
    psr_zero: float
    dsr: float
    sharpe_annualized: float | None
    benchmark_annualized: float | None

    def canonical_json(self) -> str:
        """Return the canonical JSON of this result."""
        return canonical_json(self)

    def digest(self) -> str:
        """Return the SHA-256 hex digest of this result."""
        return config_hash(self)


def return_moments(returns: npt.ArrayLike) -> ReturnMoments | NotComputable:
    """Sharpe ratio, skewness and kurtosis of a return series, all per observation.

    Raises:
        DataError: if the returns are not a one-dimensional array of finite numbers.
    """
    x = np.asarray(returns, dtype=np.float64)
    if x.ndim != 1:
        raise DataError(f"returns must be one-dimensional, got {x.ndim} dimensions")
    if not np.all(np.isfinite(x)):
        raise DataError("returns must be finite numbers")
    if x.size < 2:
        return NotComputable(reason=f"{x.size} observations, at least 2 are needed")
    if np.ptp(x) == 0.0:
        return NotComputable(reason="the series is constant")
    d = x - x.mean()
    m2 = float(np.mean(d**2))
    return ReturnMoments(
        n_observations=int(x.size),
        sharpe=float(x.mean() / x.std(ddof=1)),
        skewness=float(np.mean(d**3)) / m2**1.5,
        kurtosis=float(np.mean(d**4)) / m2**2,
    )


def expected_max_sharpe(n_trials: int, sharpe_variance: float) -> float:
    """Expected maximum Sharpe ratio of ``n_trials`` trials of no skill (zero for one trial).

    Raises:
        ConfigError: if ``n_trials < 1`` or the variance is negative or not finite.
    """
    if n_trials < 1:
        raise ConfigError(f"n_trials must be at least 1, got {n_trials}")
    if not (math.isfinite(sharpe_variance) and sharpe_variance >= 0.0):
        raise ConfigError(f"sharpe_variance must be finite and >= 0, got {sharpe_variance}")
    if n_trials == 1:
        return 0.0
    z = (1.0 - EULER_GAMMA) * _NORMAL.inv_cdf(1.0 - 1.0 / n_trials) + EULER_GAMMA * (
        _NORMAL.inv_cdf(1.0 - 1.0 / (n_trials * math.e))
    )
    return math.sqrt(sharpe_variance) * z


def probabilistic_sharpe(
    sharpe: float, benchmark: float, n_observations: int, skewness: float, kurtosis: float
) -> float | NotComputable:
    """Probability that the true Sharpe ratio exceeds ``benchmark`` (all per observation).

    Raises:
        ConfigError: if ``n_observations < 2``.
    """
    if n_observations < 2:
        raise ConfigError(f"n_observations must be at least 2, got {n_observations}")
    term = 1.0 - skewness * sharpe + (kurtosis - 1.0) / 4.0 * sharpe**2
    if not term > 0.0:
        return NotComputable(
            reason=f"the variance term 1 - g3*SR + (g4-1)/4*SR^2 is {term:.6g}, not positive"
        )
    return _NORMAL.cdf((sharpe - benchmark) * math.sqrt(n_observations - 1) / math.sqrt(term))


def deflated_sharpe(
    returns: npt.ArrayLike, trials: TrialCounts, config: DsrConfig
) -> DeflatedSharpe | NotComputable:
    """Deflated Sharpe ratio of ``returns`` against the best of ``trials.n_trials`` trials.

    Raises:
        DataError: if the returns are not a one-dimensional array of finite numbers.
    """
    x = np.asarray(returns, dtype=np.float64)
    moments = return_moments(x)
    if isinstance(moments, NotComputable):
        return moments
    if moments.n_observations < config.min_observations:
        return NotComputable(
            reason=f"{moments.n_observations} observations, fewer than min_observations "
            f"({config.min_observations})"
        )
    if trials.n_trials == 1:
        benchmark = 0.0
    elif trials.sharpe_variance is None:
        return NotComputable(
            reason=f"{trials.n_trials} trials but {trials.n_statistics} trial statistics; the "
            "cross-trial variance needs at least 2"
        )
    else:
        benchmark = expected_max_sharpe(trials.n_trials, trials.sharpe_variance)
    args = (moments.n_observations, moments.skewness, moments.kurtosis)
    psr_zero = probabilistic_sharpe(moments.sharpe, 0.0, *args)
    dsr = probabilistic_sharpe(moments.sharpe, benchmark, *args)
    if isinstance(psr_zero, NotComputable):
        return psr_zero
    if isinstance(dsr, NotComputable):  # pragma: no cover - same term as psr_zero
        return dsr
    scale = None if config.periods_per_year is None else math.sqrt(config.periods_per_year)
    return DeflatedSharpe(
        config=config,
        trials=trials,
        n_observations=moments.n_observations,
        sharpe=moments.sharpe,
        skewness=moments.skewness,
        kurtosis=moments.kurtosis,
        benchmark=benchmark,
        psr_zero=psr_zero,
        dsr=dsr,
        sharpe_annualized=None if scale is None else moments.sharpe * scale,
        benchmark_annualized=None if scale is None else benchmark * scale,
    )


def ledger_trials(ledger: Ledger, run_id: str) -> TrialCounts:
    """Trials of the run's family when the run was recorded (ADR 0006 section 5).

    Raises:
        LedgerError: if no run has this id.
        DataError: if the run is not a trial.
    """
    record = ledger.get(run_id)
    if record.trial_index is None:
        raise DataError(f"run {run_id} is a {record.run_kind} run, not a trial")
    n_trials = record.trials
    family = [
        run
        for run in ledger.list_runs()
        if run.counted
        and run.family == record.family
        and run.trial_index is not None
        and run.trial_index <= n_trials
    ]
    statistics = [run.statistic for run in family if run.statistic is not None]
    variance = float(np.var(statistics, ddof=1)) if len(statistics) >= 2 else None
    return TrialCounts(
        family=record.family,
        run_id=run_id,
        n_trials=n_trials,
        n_confirmatory=sum(run.run_kind == "confirmatory" for run in family),
        n_statistics=len(statistics),
        sharpe_variance=variance,
    )


def deflated_sharpe_for_run(
    ledger: Ledger, run_id: str, returns: npt.ArrayLike, config: DsrConfig
) -> DeflatedSharpe | NotComputable:
    """Deflated Sharpe ratio of a recorded run, with ``N`` and ``V`` read from the ledger.

    When the run stored a statistic, it must equal the per-observation Sharpe ratio of
    ``returns``; a mismatch usually means annualized and per-observation values were mixed.

    Raises:
        LedgerError: if no run has this id.
        DataError: if the run is not a trial, the returns are invalid, or the stored statistic
            does not match the returns.
    """
    trials = ledger_trials(ledger, run_id)
    stored = ledger.get(run_id).statistic
    moments = return_moments(returns)
    if (
        stored is not None
        and isinstance(moments, ReturnMoments)
        and not math.isclose(stored, moments.sharpe, rel_tol=STATISTIC_RTOL, abs_tol=1e-15)
    ):
        raise DataError(
            f"run {run_id} stored statistic {stored!r}, but the per-observation Sharpe ratio of "
            f"the returns is {moments.sharpe!r}; ledger statistics must be per-observation "
            "Sharpe ratios at the frequency of the returns"
        )
    return deflated_sharpe(returns, trials, config)
