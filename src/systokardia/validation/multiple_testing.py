"""Holm and Benjamini-Hochberg corrections for several tests (FR-V6).

For ``m`` p-values sorted as ``p(1) <= ... <= p(m)``, the adjusted p-values are::

    Holm:                 max over j <= i of  min(1, (m - j + 1) * p(j))
    Benjamini-Hochberg:   min over j >= i of  min(1, m / j * p(j))

A test is rejected when its adjusted p-value is at or below ``alpha``.

Holm (1979) controls the probability of any false rejection under every kind of dependence
between the tests. Benjamini and Hochberg (1995) control the expected share of false rejections
among the rejections; that holds for independent tests and for positive regression dependence,
not for every dependence.

ADR 0006 section 5 decides where each one is used: Holm across the two primary hypotheses, and
Benjamini-Hochberg inside a family for secondary results. Both are valid only if the input holds
every test that was run, not a selection of them. This module cannot check that.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Annotated, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from systokardia.core.config import Config
from systokardia.core.errors import DataError
from systokardia.core.hashing import canonical_json, config_hash
from systokardia.validation.results import NotComputable

REPORT_VERSION: Literal[1] = 1


class CorrectionConfig(Config):
    """Correction method and significance level. Neither has a default."""

    method: Literal["holm", "benjamini-hochberg"]
    alpha: Annotated[float, Field(gt=0.0, lt=1.0)]


class CorrectedTest(BaseModel):
    """One test with its raw and adjusted p-value and the decision at ``alpha``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    p_value: float
    adjusted_p_value: float
    rejected: bool


class CorrectionReport(BaseModel):
    """All corrected tests, sorted by name."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    version: Literal[1] = REPORT_VERSION
    config: CorrectionConfig
    n_tests: int
    n_rejected: int
    tests: tuple[CorrectedTest, ...]

    def canonical_json(self) -> str:
        """Return the canonical JSON of this report."""
        return canonical_json(self)

    def digest(self) -> str:
        """Return the SHA-256 hex digest of this report."""
        return config_hash(self)


def correct_p_values(
    p_values: Mapping[str, float], config: CorrectionConfig
) -> CorrectionReport | NotComputable:
    """Adjust the named p-values together and decide each test at ``config.alpha``.

    Raises:
        DataError: if a p-value is not a number in ``[0, 1]``.
    """
    names = sorted(p_values)
    if not names:
        return NotComputable(reason="no p-values to correct")
    for name in names:
        if not 0.0 <= p_values[name] <= 1.0:
            raise DataError(f"p-value of {name} must be in [0, 1], got {p_values[name]}")
    p = np.array([p_values[name] for name in names], dtype=np.float64)
    m = p.size
    order = np.argsort(p, kind="stable")
    ranks = np.arange(1, m + 1)
    if config.method == "holm":
        stepped = np.maximum.accumulate((m - ranks + 1) * p[order])
    else:
        stepped = np.minimum.accumulate((m / ranks * p[order])[::-1])[::-1]
    adjusted = np.empty(m)
    adjusted[order] = np.minimum(stepped, 1.0)
    tests = tuple(
        CorrectedTest(
            name=name,
            p_value=float(raw),
            adjusted_p_value=float(value),
            rejected=bool(value <= config.alpha),
        )
        for name, raw, value in zip(names, p, adjusted, strict=True)
    )
    return CorrectionReport(
        config=config,
        n_tests=m,
        n_rejected=sum(test.rejected for test in tests),
        tests=tests,
    )
