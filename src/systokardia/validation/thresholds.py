"""Versioned thresholds that turn numbers into pass, warn and fail flags.

The thresholds are project conventions, not laws. A published version never changes: a different
value needs a new entry in :data:`THRESHOLD_VERSIONS`, and a report names the version and digest
it used. A test pins the digest of every version.

Sources: a PBO above 0.05 is the customary rejection level in Bailey, Borwein, Lopez de Prado and
Zhu (2017); 0.95 and 0.05 are the usual 5% level. The coverage of the bootstrap interval was
measured with this project's code (docs/METHODOLOGY.md). Every warn bound, and the walk-forward and
cross-validation rules, are choices of this project (owner decision, 2026-12-26).

Version 1 was completed on the same day with the "not applicable" lists, the calibration bounds and
the sample size for a bootstrap pass, before any case study was run or any report recorded.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Annotated

from pydantic import Field

from systokardia.core.config import Config
from systokardia.core.errors import ConfigError

_Unit = Annotated[float, Field(ge=0.0, le=1.0)]


class Thresholds(Config):
    """One version of the flag thresholds. Performance is the net mean return or Sharpe ratio."""

    version: Annotated[int, Field(ge=1)]
    #: Pooled out-of-sample performance must be above this.
    walk_forward_min_performance: float
    #: The share of folds with positive performance must be above this.
    walk_forward_min_positive_share: _Unit
    #: Quantile of the path performance that must be above ``cv_min_performance`` to pass.
    cv_path_quantile: _Unit
    cv_min_performance: float
    dsr_pass: _Unit
    dsr_warn: _Unit
    pbo_pass: _Unit
    pbo_warn: _Unit
    #: Confidence levels whose lower bound must be above zero.
    bootstrap_pass_confidence: _Unit
    bootstrap_warn_confidence: _Unit
    multiple_testing_alpha: _Unit
    baseline_alpha: _Unit
    #: P-value of the joint calibration test at or above which the flag is pass or warn.
    calibration_pass_p: _Unit
    calibration_warn_p: _Unit
    #: Below this many observations the bootstrap flag is never better than warn.
    bootstrap_pass_min_observations: Annotated[int, Field(ge=1)]
    #: Measured coverage of the 95% Sharpe ratio interval, as (observations, coverage).
    bootstrap_coverage_95: tuple[tuple[int, _Unit], ...]
    #: Sections that do not apply to a study that only compares forecasts.
    not_applicable_forecast_study: tuple[str, ...]
    #: Sections that do not apply to a study of traded returns that gives no forecast.
    not_applicable_return_study: tuple[str, ...]
    #: Sections that do not apply when the forecast is a probability.
    not_applicable_probability_forecast: tuple[str, ...]


THRESHOLD_VERSIONS: Mapping[int, Thresholds] = MappingProxyType(
    {
        1: Thresholds(
            version=1,
            walk_forward_min_performance=0.0,
            walk_forward_min_positive_share=0.5,
            cv_path_quantile=0.05,
            cv_min_performance=0.0,
            dsr_pass=0.95,
            dsr_warn=0.90,
            pbo_pass=0.05,
            pbo_warn=0.50,
            bootstrap_pass_confidence=0.95,
            bootstrap_warn_confidence=0.90,
            multiple_testing_alpha=0.05,
            baseline_alpha=0.05,
            calibration_pass_p=0.10,
            calibration_warn_p=0.05,
            bootstrap_pass_min_observations=500,
            bootstrap_coverage_95=(
                (25, 0.896),
                (50, 0.916),
                (100, 0.926),
                (250, 0.937),
                (500, 0.943),
                (1000, 0.948),
            ),
            not_applicable_forecast_study=(
                "walk_forward",
                "cross_validation",
                "deflated_sharpe",
                "pbo",
                "bootstrap",
            ),
            not_applicable_return_study=("calibration",),
            not_applicable_probability_forecast=("calibration",),
        ),
    }
)
#: The version new reports use unless they name another one.
DEFAULT_THRESHOLDS = 1


def thresholds(version: int = DEFAULT_THRESHOLDS) -> Thresholds:
    """Return a published version of the thresholds.

    Raises:
        ConfigError: if there is no such version.
    """
    try:
        return THRESHOLD_VERSIONS[version]
    except KeyError:
        known = ", ".join(str(v) for v in THRESHOLD_VERSIONS)
        raise ConfigError(f"no thresholds version {version}; published versions: {known}") from None
