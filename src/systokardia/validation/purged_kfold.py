"""Purged k-fold cross-validation with an embargo (FR-V2), after Lopez de Prado (2018), ch. 7.

The observations are cut into ``n_splits`` contiguous test folds in time order; fold sizes
differ by at most one, larger folds first. For each fold every other observation is a training
candidate, and then:

- **Purge.** A candidate is removed if its label interval ``(obs_time, label_end]`` meets the
  test fold's information interval, from the fold's first observation time to its latest label
  end (:meth:`LabeledObservations.window`). Purging follows the intervals, not positions, so a
  long label far before the fold is purged too.
- **Embargo.** After purging, the first ``embargo`` remaining observations after the fold are
  removed as well, looking only up to the next test run when several runs are tested at once
  (CPCV). They follow the test data closely in time, and their features can carry information
  from it (serial correlation), even though their labels do not overlap.

With zero label horizon and zero embargo nothing is purged or embargoed and the result is
ordinary contiguous k-fold. Because label intervals are half-open, the same holds for a return
series whose labels end at the next observation.
"""

from __future__ import annotations

from typing import Annotated, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from systokardia.core.config import Config
from systokardia.core.errors import ConfigError
from systokardia.core.hashing import canonical_json, config_hash
from systokardia.validation.labels import IntArray, LabeledObservations
from systokardia.validation.splits import Split

REPORT_VERSION: Literal[1] = 1


class PurgedKFoldConfig(Config):
    """Number of folds and the embargo in observations."""

    n_splits: Annotated[int, Field(ge=2)]
    embargo: Annotated[int, Field(ge=0)] = 0


class PurgedFold(BaseModel):
    """One fold: its test range ``[test_start, test_stop)`` and the size of each role."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    fold: int
    test_start: int
    test_stop: int
    n_train: int
    n_purged: int
    n_embargoed: int

    @property
    def n_test(self) -> int:
        return self.test_stop - self.test_start


class PurgedKFoldReport(BaseModel):
    """The folds of a purged k-fold run."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    version: Literal[1] = REPORT_VERSION
    config: PurgedKFoldConfig
    n_observations: int
    folds: tuple[PurgedFold, ...]

    @property
    def n_folds(self) -> int:
        return len(self.folds)

    def canonical_json(self) -> str:
        """Return the canonical JSON of this report."""
        return canonical_json(self)

    def digest(self) -> str:
        """Return the SHA-256 hex digest of this report."""
        return config_hash(self)


def contiguous_groups(n: int, n_groups: int) -> list[IntArray]:
    """Cut ``0..n-1`` into ``n_groups`` contiguous groups whose sizes differ by at most one.

    Raises:
        ConfigError: if there are fewer observations than groups.
    """
    if n < n_groups:
        raise ConfigError(f"{n_groups} groups needs at least {n_groups} observations, got {n}")
    return [g.astype(np.int64) for g in np.array_split(np.arange(n, dtype=np.int64), n_groups)]


def purge_and_embargo(obs: LabeledObservations, test: IntArray, embargo: int, name: str) -> Split:
    """The split that tests ``test`` and trains on every other observation it may use.

    ``test`` may be several runs of contiguous observations (CPCV); each run is purged on its
    own, and its embargo looks only up to the start of the next run. ``name`` labels the split
    in error messages, for example ``"fold 2"``.

    Raises:
        ConfigError: if no training observation is left.
    """
    n = len(obs)
    in_test = np.zeros(n, dtype=bool)
    in_test[test] = True
    purged = np.zeros(n, dtype=bool)
    embargoed = np.zeros(n, dtype=bool)
    edges = np.diff(np.concatenate([[0], in_test.astype(np.int8), [0]]))
    starts = np.flatnonzero(edges == 1)
    stops = np.flatnonzero(edges == -1)
    candidates = np.flatnonzero(~in_test)
    for start, stop in zip(starts, stops, strict=True):
        group = np.arange(start, stop, dtype=np.int64)
        purged[obs.overlapping(candidates, *obs.window(group))] = True
    limits = np.append(starts[1:], n)
    for stop, limit in zip(stops, limits, strict=True):
        after = np.flatnonzero(~purged[stop:limit]) + stop
        embargoed[after[:embargo]] = True
    embargoed &= ~purged
    train = np.flatnonzero(~in_test & ~purged & ~embargoed)
    if train.size == 0:
        raise ConfigError(f"{name} has no training observations left after purging")
    return Split(
        train=train,
        test=np.sort(test),
        purged=np.flatnonzero(purged),
        embargoed=np.flatnonzero(embargoed),
    )


def purged_kfold(obs: LabeledObservations, config: PurgedKFoldConfig) -> tuple[Split, ...]:
    """The purged k-fold splits of ``obs``, one per test fold, in time order.

    Raises:
        ConfigError: if there are fewer observations than folds, or a fold has no training
            observations left after purging and the embargo.
    """
    try:
        groups = contiguous_groups(len(obs), config.n_splits)
    except ConfigError as exc:
        raise ConfigError(f"purged k-fold with {exc}") from exc
    return tuple(
        purge_and_embargo(obs, group, config.embargo, f"fold {fold}")
        for fold, group in enumerate(groups)
    )


def purged_kfold_report(obs: LabeledObservations, config: PurgedKFoldConfig) -> PurgedKFoldReport:
    """The folds of :func:`purged_kfold` with the number of observations in each role.

    Raises:
        ConfigError: as :func:`purged_kfold`.
    """
    folds = tuple(
        PurgedFold(
            fold=k,
            test_start=int(s.test[0]),
            test_stop=int(s.test[-1]) + 1,
            n_train=int(s.train.size),
            n_purged=int(s.purged.size),
            n_embargoed=int(s.embargoed.size),
        )
        for k, s in enumerate(purged_kfold(obs, config))
    )
    return PurgedKFoldReport(config=config, n_observations=len(obs), folds=folds)
