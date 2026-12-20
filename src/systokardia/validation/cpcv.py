"""Combinatorial purged cross-validation and its backtest paths (FR-V2).

After Lopez de Prado (2018), chapter 12. The observations form ``n_groups`` contiguous groups
(:func:`contiguous_groups`). Every choice of ``n_test_groups`` of them is one split, so there
are ``C(N, k)`` splits, listed in lexicographic order of their test groups. Each split is purged
and embargoed around every run of test observations (:func:`purge_and_embargo`).

Each group is tested in ``C(N - 1, k - 1)`` splits, which is also ``k / N * C(N, k)``, the
number of backtest paths. Path ``p`` takes, for every group, the ``p``-th split (in split
order) that tests the group; stringing those test predictions together in group order gives
one out-of-sample backtest over all observations. Every split's test groups are used once
across the paths.

The number of splits grows fast, so configurations with more than :data:`MAX_SPLITS` are
refused.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from math import comb
from typing import Annotated, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from systokardia.core.config import Config
from systokardia.core.errors import ConfigError
from systokardia.core.hashing import canonical_json, config_hash
from systokardia.validation.labels import IntArray, LabeledObservations
from systokardia.validation.purged_kfold import contiguous_groups, purge_and_embargo
from systokardia.validation.splits import Split

REPORT_VERSION: Literal[1] = 1
#: Largest number of splits a configuration may ask for.
MAX_SPLITS = 10_000


class CpcvConfig(Config):
    """Number of groups ``N``, test groups per split ``k`` and the embargo in observations."""

    n_groups: Annotated[int, Field(ge=2)]
    n_test_groups: Annotated[int, Field(ge=1)]
    embargo: Annotated[int, Field(ge=0)] = 0

    @model_validator(mode="after")
    def _sizes(self) -> CpcvConfig:
        n, k = self.n_groups, self.n_test_groups
        if k >= n:
            raise ValueError(f"n_test_groups ({k}) must be smaller than n_groups ({n})")
        if comb(n, k) > MAX_SPLITS:
            raise ValueError(f"C({n}, {k}) = {comb(n, k)} splits is over the limit {MAX_SPLITS}")
        return self


@dataclass(frozen=True, eq=False)
class CpcvPlan:
    """The groups, splits and backtest paths of one CPCV run.

    ``test_groups[s]`` are the groups split ``s`` tests; ``paths[p][g]`` is the split whose
    test predictions path ``p`` uses for group ``g``.
    """

    groups: tuple[IntArray, ...]
    test_groups: tuple[tuple[int, ...], ...]
    splits: tuple[Split, ...]
    paths: tuple[tuple[int, ...], ...]

    @property
    def n_splits(self) -> int:
        return len(self.splits)

    @property
    def n_paths(self) -> int:
        return len(self.paths)

    def path_pieces(self, path: int) -> list[tuple[int, int]]:
        """``(group, split)`` pairs of one path, in group order."""
        return list(enumerate(self.paths[path]))


class CpcvSplit(BaseModel):
    """One split: its test groups and the size of each role."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    split: int
    test_groups: tuple[int, ...]
    n_test: int
    n_train: int
    n_purged: int
    n_embargoed: int


class CpcvReport(BaseModel):
    """The groups, splits and paths of a CPCV run."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    version: Literal[1] = REPORT_VERSION
    config: CpcvConfig
    n_observations: int
    group_ranges: tuple[tuple[int, int], ...]
    splits: tuple[CpcvSplit, ...]
    paths: tuple[tuple[int, ...], ...]

    @property
    def n_splits(self) -> int:
        return len(self.splits)

    @property
    def n_paths(self) -> int:
        return len(self.paths)

    def canonical_json(self) -> str:
        """Return the canonical JSON of this report."""
        return canonical_json(self)

    def digest(self) -> str:
        """Return the SHA-256 hex digest of this report."""
        return config_hash(self)


def _paths(n_groups: int, test_groups: list[tuple[int, ...]]) -> tuple[tuple[int, ...], ...]:
    by_group: list[list[int]] = [[] for _ in range(n_groups)]
    for s, groups in enumerate(test_groups):
        for g in groups:
            by_group[g].append(s)
    n_paths = len(by_group[0])
    return tuple(tuple(by_group[g][p] for g in range(n_groups)) for p in range(n_paths))


def cpcv(obs: LabeledObservations, config: CpcvConfig) -> CpcvPlan:
    """The CPCV splits and backtest paths of ``obs``.

    Raises:
        ConfigError: if there are fewer observations than groups, or a split has no training
            observations left after purging and the embargo.
    """
    try:
        groups = contiguous_groups(len(obs), config.n_groups)
    except ConfigError as exc:
        raise ConfigError(f"CPCV with {exc}") from exc
    test_groups = list(itertools.combinations(range(config.n_groups), config.n_test_groups))
    splits = tuple(
        purge_and_embargo(
            obs, np.concatenate([groups[g] for g in chosen]), config.embargo, f"split {s}"
        )
        for s, chosen in enumerate(test_groups)
    )
    return CpcvPlan(
        groups=tuple(groups),
        test_groups=tuple(test_groups),
        splits=splits,
        paths=_paths(config.n_groups, test_groups),
    )


def cpcv_report(obs: LabeledObservations, config: CpcvConfig) -> CpcvReport:
    """The groups, splits and paths of :func:`cpcv` with the size of each role per split.

    Raises:
        ConfigError: as :func:`cpcv`.
    """
    plan = cpcv(obs, config)
    return CpcvReport(
        config=config,
        n_observations=len(obs),
        group_ranges=tuple((int(g[0]), int(g[-1]) + 1) for g in plan.groups),
        splits=tuple(
            CpcvSplit(
                split=s,
                test_groups=plan.test_groups[s],
                n_test=int(split.test.size),
                n_train=int(split.train.size),
                n_purged=int(split.purged.size),
                n_embargoed=int(split.embargoed.size),
            )
            for s, split in enumerate(plan.splits)
        ),
        paths=plan.paths,
    )
