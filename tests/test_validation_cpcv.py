"""Tests for combinatorial purged cross-validation and its backtest paths (P1-10, FR-V2).

Observation times and label ends here are small hand-built integers, test inputs only.
"""

from __future__ import annotations

import json
from collections import Counter
from math import comb

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from systokardia.core import ConfigError
from systokardia.validation import (
    CpcvConfig,
    LabeledObservations,
    PurgedKFoldConfig,
    cpcv,
    cpcv_report,
    purged_kfold,
)


def horizon(n: int, h: int) -> LabeledObservations:
    """Observations at 0..n-1 whose label ends ``h`` time units later."""
    times = np.arange(n, dtype=np.int64)
    return LabeledObservations(times, times + h)


# Hand-worked example: N = 6 groups of 2 observations, k = 2 test groups.
#
# C(6, 2) = 15 splits, in lexicographic order of their test groups. Each group is tested in
# C(5, 1) = 5 splits, so there are 5 paths (k / N * C(N, k) = 2 / 6 * 15 = 5). Path p takes,
# for each group, the p-th split that tests it.

SPLIT_GROUPS = [
    (0, 1), (0, 2), (0, 3), (0, 4), (0, 5),
    (1, 2), (1, 3), (1, 4), (1, 5),
    (2, 3), (2, 4), (2, 5),
    (3, 4), (3, 5),
    (4, 5),
]  # fmt: skip
PATHS = [
    (0, 0, 1, 2, 3, 4),
    (1, 5, 5, 6, 7, 8),
    (2, 6, 9, 9, 10, 11),
    (3, 7, 10, 12, 12, 13),
    (4, 8, 11, 13, 14, 14),
]


def test_hand_worked_splits_and_paths() -> None:
    plan = cpcv(horizon(12, 0), CpcvConfig(n_groups=6, n_test_groups=2))
    assert plan.test_groups == tuple(SPLIT_GROUPS)
    assert plan.paths == tuple(PATHS)
    assert [g.tolist() for g in plan.groups] == [[0, 1], [2, 3], [4, 5], [6, 7], [8, 9], [10, 11]]
    assert plan.splits[6].test.tolist() == [2, 3, 6, 7]
    assert plan.splits[6].train.tolist() == [0, 1, 4, 5, 8, 9, 10, 11]


def test_purging_and_embargo_apply_to_each_test_group() -> None:
    # Split 6 tests groups 1 (observations 2, 3) and 3 (6, 7); label of i ends at i + 2.
    # Group 1 has information interval (2, 5]: observations 1 and 4 meet it. Group 3 has
    # (6, 9]: observations 5 and 8 meet it. The embargo after group 1 looks only up to the
    # next test group and finds nothing left; after group 3 it removes observation 9.
    plan = cpcv(horizon(12, 2), CpcvConfig(n_groups=6, n_test_groups=2, embargo=1))
    split = plan.splits[6]
    assert split.test.tolist() == [2, 3, 6, 7]
    assert split.purged.tolist() == [1, 4, 5, 8]
    assert split.embargoed.tolist() == [9]
    assert split.train.tolist() == [0, 10, 11]


def test_one_test_group_is_purged_kfold() -> None:
    obs = horizon(20, 3)
    plan = cpcv(obs, CpcvConfig(n_groups=5, n_test_groups=1, embargo=2))
    folds = purged_kfold(obs, PurgedKFoldConfig(n_splits=5, embargo=2))
    assert plan.paths == ((0, 1, 2, 3, 4),)
    for a, b in zip(plan.splits, folds, strict=True):
        assert a.train.tolist() == b.train.tolist()
        assert a.purged.tolist() == b.purged.tolist()
        assert a.embargoed.tolist() == b.embargoed.tolist()


def test_path_predictions_assemble_one_backtest_per_path() -> None:
    plan = cpcv(horizon(12, 0), CpcvConfig(n_groups=6, n_test_groups=2))
    for p in range(plan.n_paths):
        pieces = plan.path_pieces(p)
        assert [g for g, _ in pieces] == list(range(6))
        covered = np.concatenate([plan.groups[g] for g, _ in pieces])
        assert covered.tolist() == list(range(12))
        for g, s in pieces:
            assert set(plan.groups[g].tolist()) <= set(plan.splits[s].test.tolist())


@pytest.mark.parametrize(
    "fields",
    [
        {"n_groups": 1, "n_test_groups": 1},
        {"n_groups": 4, "n_test_groups": 0},
        {"n_groups": 4, "n_test_groups": 4},
        {"n_groups": 4, "n_test_groups": 1, "embargo": -1},
        {"n_groups": 4, "n_test_groups": 1, "other": 1},
    ],
)
def test_bad_configs_are_rejected(fields: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        CpcvConfig.model_validate(fields)


def test_too_many_splits_are_refused() -> None:
    with pytest.raises(ValidationError, match="C\\(40, 20\\)"):
        CpcvConfig(n_groups=40, n_test_groups=20)


def test_too_few_observations_is_refused() -> None:
    with pytest.raises(ConfigError, match="needs at least 6 observations, got 5"):
        cpcv(horizon(5, 0), CpcvConfig(n_groups=6, n_test_groups=2))


def test_a_split_without_training_data_is_refused() -> None:
    with pytest.raises(ConfigError, match="split 0 has no training observations left"):
        cpcv(horizon(6, 10), CpcvConfig(n_groups=3, n_test_groups=1))


def test_report() -> None:
    cfg = CpcvConfig(n_groups=6, n_test_groups=2, embargo=1)
    report = cpcv_report(horizon(12, 2), cfg)
    assert (report.n_splits, report.n_paths) == (15, 5)
    assert report.group_ranges[1] == (2, 4)
    assert report.splits[6].test_groups == (1, 3)
    assert (report.splits[6].n_train, report.splits[6].n_purged) == (3, 4)
    assert report.paths == tuple(PATHS)
    data = json.loads(report.canonical_json())
    assert data["version"] == 1
    assert data["config"] == {"embargo": 1, "n_groups": 6, "n_test_groups": 2}
    assert report.digest() == cpcv_report(horizon(12, 2), cfg).digest()


# Properties


@settings(max_examples=60, deadline=None)
@given(st.integers(2, 8), st.data())
def test_cpcv_counts_and_paths(n_groups: int, data: st.DataObject) -> None:
    k = data.draw(st.integers(1, n_groups - 1))
    n = data.draw(st.integers(n_groups, 3 * n_groups))
    plan = cpcv(horizon(n, 0), CpcvConfig(n_groups=n_groups, n_test_groups=k))
    assert plan.n_splits == comb(n_groups, k)
    assert plan.n_paths == comb(n_groups, k) * k // n_groups
    assert plan.n_paths == comb(n_groups - 1, k - 1)
    tested = Counter(g for groups in plan.test_groups for g in groups)
    assert set(tested.values()) == {plan.n_paths}
    # Each split's test groups appear across the paths exactly once each.
    uses = Counter((p[g], g) for p in plan.paths for g in range(n_groups))
    assert set(uses.values()) == {1}
    for p in plan.paths:
        for g, s in enumerate(p):
            assert g in plan.test_groups[s]
    for s, split in enumerate(plan.splits):
        test = np.concatenate([plan.groups[g] for g in plan.test_groups[s]])
        assert split.test.tolist() == np.sort(test).tolist()
        roles = np.concatenate([split.train, split.test, split.purged, split.embargoed])
        assert np.array_equal(np.sort(roles), np.arange(n))


@settings(max_examples=60, deadline=None)
@given(st.integers(3, 6), st.integers(0, 4), st.integers(0, 3), st.data())
def test_cpcv_purging_property(n_groups: int, h: int, embargo: int, data: st.DataObject) -> None:
    k = data.draw(st.integers(1, n_groups - 1))
    n = data.draw(st.integers(4 * n_groups, 6 * n_groups))
    obs = horizon(n, h)
    error = ""
    try:
        plan = cpcv(obs, CpcvConfig(n_groups=n_groups, n_test_groups=k, embargo=embargo))
    except ConfigError as exc:
        error = str(exc)
    if error:
        # Purging and the embargo can leave a split with no training data; only that refusal.
        assert "no training observations left" in error
        return
    for split in plan.splits:
        for i in split.train:
            for j in split.test:
                lower = max(obs.obs_time[i], obs.obs_time[j])
                upper = min(obs.label_end[i], obs.label_end[j])
                assert lower >= upper
