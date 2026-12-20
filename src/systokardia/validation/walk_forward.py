"""Walk-forward evaluation with train, gap and test windows (FR-V1).

Windows are counted in observations. Fold ``k`` tests the ``test_size`` observations that start
at ``train_size + gap + k * step``. In front of them lie ``gap`` observations that are left out,
and in front of those the training window: the ``train_size`` observations before the gap
(``rolling``), or every observation from the first one (``anchored``). Folds continue while a
full test window fits; test windows never overlap, because ``step >= test_size``.

No look-ahead: every training label must end by the time the test window starts, that is
``label_end[i] <= obs_time[first test observation]`` for every training observation ``i``. A
gap shorter than the label horizon is refused with the gap the fold would need, rather than
repaired by dropping observations silently.
"""

from __future__ import annotations

from typing import Annotated, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from systokardia.core.config import Config
from systokardia.core.errors import ConfigError
from systokardia.core.hashing import canonical_json, config_hash
from systokardia.validation.labels import LabeledObservations
from systokardia.validation.splits import Split

REPORT_VERSION: Literal[1] = 1

Count = Annotated[int, Field(ge=1)]


class WalkForwardConfig(Config):
    """Window sizes in observations. ``step`` defaults to ``test_size``."""

    scheme: Literal["rolling", "anchored"] = "rolling"
    train_size: Count
    test_size: Count
    gap: Annotated[int, Field(ge=0)] = 0
    step: Count | None = None

    @model_validator(mode="after")
    def _step_keeps_tests_apart(self) -> WalkForwardConfig:
        if self.step is not None and self.step < self.test_size:
            raise ValueError(
                f"step ({self.step}) must be at least test_size ({self.test_size}), "
                "so that test windows do not overlap"
            )
        return self

    @property
    def effective_step(self) -> int:
        """The step between test windows."""
        return self.test_size if self.step is None else self.step


class FoldWindows(BaseModel):
    """Index ranges of one fold, each as ``[start, stop)``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    fold: int
    train_start: int
    train_stop: int
    gap_start: int
    gap_stop: int
    test_start: int
    test_stop: int

    @property
    def n_train(self) -> int:
        return self.train_stop - self.train_start

    @property
    def n_gap(self) -> int:
        return self.gap_stop - self.gap_start

    @property
    def n_test(self) -> int:
        return self.test_stop - self.test_start


class WalkForwardReport(BaseModel):
    """The folds of a walk-forward evaluation and how much of the data they test."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    version: Literal[1] = REPORT_VERSION
    config: WalkForwardConfig
    n_observations: int
    folds: tuple[FoldWindows, ...]
    n_tested: int
    n_untested_between: int
    n_untested_tail: int

    @property
    def n_folds(self) -> int:
        return len(self.folds)

    def canonical_json(self) -> str:
        """Return the canonical JSON of this report."""
        return canonical_json(self)

    def digest(self) -> str:
        """Return the SHA-256 hex digest of this report."""
        return config_hash(self)


def _windows(n: int, config: WalkForwardConfig) -> list[FoldWindows]:
    needed = config.train_size + config.gap + config.test_size
    if n < needed:
        raise ConfigError(f"walk-forward needs at least {needed} observations, got {n}")
    folds: list[FoldWindows] = []
    test_start = config.train_size + config.gap
    while test_start + config.test_size <= n:
        gap_start = test_start - config.gap
        train_start = 0 if config.scheme == "anchored" else gap_start - config.train_size
        folds.append(
            FoldWindows(
                fold=len(folds),
                train_start=train_start,
                train_stop=gap_start,
                gap_start=gap_start,
                gap_stop=test_start,
                test_start=test_start,
                test_stop=test_start + config.test_size,
            )
        )
        test_start += config.effective_step
    return folds


def _check_horizon(obs: LabeledObservations, fold: FoldWindows) -> None:
    train_end = int(obs.label_end[fold.train_start : fold.train_stop].max())
    test_time = int(obs.obs_time[fold.test_start])
    if train_end <= test_time:
        return
    later = np.flatnonzero(obs.obs_time[fold.train_stop :] >= train_end)
    need = (
        f"this fold needs a gap of {int(later[0])} observations"
        if later.size
        else "no gap fits in the data"
    )
    raise ConfigError(
        f"walk-forward fold {fold.fold}: training labels end at {train_end}, after the test "
        f"window starts at {test_time}; {need}"
    )


def _folds(obs: LabeledObservations, config: WalkForwardConfig) -> list[FoldWindows]:
    folds = _windows(len(obs), config)
    for fold in folds:
        _check_horizon(obs, fold)
    return folds


def walk_forward(obs: LabeledObservations, config: WalkForwardConfig) -> tuple[Split, ...]:
    """The walk-forward splits of ``obs``, in time order.

    Raises:
        ConfigError: if no full fold fits, or a gap is shorter than the label horizon.
    """
    return tuple(
        Split(
            train=np.arange(f.train_start, f.train_stop),
            test=np.arange(f.test_start, f.test_stop),
            gap=np.arange(f.gap_start, f.gap_stop),
        )
        for f in _folds(obs, config)
    )


def walk_forward_report(obs: LabeledObservations, config: WalkForwardConfig) -> WalkForwardReport:
    """The folds of :func:`walk_forward` with the number of observations each role covers.

    ``n_untested_between`` counts observations skipped between test windows when ``step`` is
    larger than ``test_size``; ``n_untested_tail`` the observations after the last test window.

    Raises:
        ConfigError: as :func:`walk_forward`.
    """
    folds = _folds(obs, config)
    n_tested = sum(f.n_test for f in folds)
    span = folds[-1].test_stop - folds[0].test_start
    return WalkForwardReport(
        config=config,
        n_observations=len(obs),
        folds=tuple(folds),
        n_tested=n_tested,
        n_untested_between=span - n_tested,
        n_untested_tail=len(obs) - folds[-1].test_stop,
    )
