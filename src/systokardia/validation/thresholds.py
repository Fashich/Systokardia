"""Versioned thresholds that turn numbers into pass, warn and fail flags.

The thresholds are project conventions, not laws. A published version never changes: a different
value needs a new entry in :data:`THRESHOLD_VERSIONS`, and a report names the version and digest
it used. A test pins the digest of every version.

Sources: a PBO above 0.05 is the customary rejection level in Bailey, Borwein, Lopez de Prado and
Zhu (2017); 0.95 and 0.05 are the usual 5% level. Every warn bound, and the walk-forward and
cross-validation rules, are choices of this project (owner decision, 2026-12-26).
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
