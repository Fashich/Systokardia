"""Tests for purged k-fold cross-validation with embargo (P1-09, FR-V2).

Observation times and label ends here are small hand-built integers, test inputs only.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from systokardia.core import ConfigError
from systokardia.validation import (
    LabeledObservations,
    PurgedKFoldConfig,
    Split,
    purged_kfold,
    purged_kfold_report,
)


def horizon(n: int, h: int) -> LabeledObservations:
    """Observations at 0..n-1 whose label ends ``h`` time units later."""
    times = np.arange(n, dtype=np.int64)
    return LabeledObservations(times, times + h)


def parts(split: Split) -> tuple[list[int], list[int], list[int], list[int]]:
    return (
        split.test.tolist(),
        split.train.tolist(),
        split.purged.tolist(),
        split.embargoed.tolist(),
    )


# Hand-worked example: 10 observations at 0..9, label of i ends at i + 2, 5 folds, embargo 1.
#
# Fold 2 tests 4 and 5. Their information interval is (4, 7]. Observation 3 has label (3, 5]
# and observation 6 has (6, 8]; both meet (4, 7], so they are purged. Observation 2 has (2, 4],
# which only touches 4, and observation 7 has (7, 9], which only touches 7: both stay. The
# embargo then removes the first remaining observation after the test fold, 7.


def test_hand_worked_example() -> None:
    splits = purged_kfold(horizon(10, 2), PurgedKFoldConfig(n_splits=5, embargo=1))
    assert [parts(s) for s in splits] == [
        ([0, 1], [4, 5, 6, 7, 8, 9], [2], [3]),
        ([2, 3], [0, 6, 7, 8, 9], [1, 4], [5]),
        ([4, 5], [0, 1, 2, 8, 9], [3, 6], [7]),
        ([6, 7], [0, 1, 2, 3, 4], [5, 8], [9]),
        ([8, 9], [0, 1, 2, 3, 4, 5, 6], [7], []),
    ]


def test_zero_horizon_and_zero_embargo_is_ordinary_kfold() -> None:
    splits = purged_kfold(horizon(7, 0), PurgedKFoldConfig(n_splits=3))
    assert [s.test.tolist() for s in splits] == [[0, 1, 2], [3, 4], [5, 6]]
    for split in splits:
        assert np.array_equal(np.sort(np.concatenate([split.train, split.test])), np.arange(7))
        assert split.purged.size == 0
        assert split.embargoed.size == 0


def test_return_series_with_zero_embargo_is_ordinary_kfold() -> None:
    obs = LabeledObservations.from_next(np.arange(6, dtype=np.int64), last_label_end=6)
    splits = purged_kfold(obs, PurgedKFoldConfig(n_splits=3))
    assert [s.purged.size for s in splits] == [0, 0, 0]
    assert [s.train.size for s in splits] == [4, 4, 4]


def test_fold_sizes_differ_by_at_most_one() -> None:
    splits = purged_kfold(horizon(11, 0), PurgedKFoldConfig(n_splits=4))
    assert [s.test.size for s in splits] == [3, 3, 3, 2]


def test_irregular_labels_are_purged_by_interval_not_by_position() -> None:
    # Observation 0 has a long label that reaches into the last fold.
    obs = LabeledObservations(np.array([0, 1, 2, 3, 4, 5]), np.array([5, 1, 2, 3, 4, 5]))
    splits = purged_kfold(obs, PurgedKFoldConfig(n_splits=3))
    assert splits[2].test.tolist() == [4, 5]
    assert splits[2].purged.tolist() == [0]
    assert splits[1].purged.tolist() == [0]


def test_too_few_observations_is_refused() -> None:
    with pytest.raises(ConfigError, match="needs at least 4 observations, got 3"):
        purged_kfold(horizon(3, 0), PurgedKFoldConfig(n_splits=4))


def test_a_fold_without_training_data_is_refused() -> None:
    with pytest.raises(ConfigError, match="fold 0 has no training observations left"):
        purged_kfold(horizon(4, 10), PurgedKFoldConfig(n_splits=2))


@pytest.mark.parametrize(
    "fields",
    [{"n_splits": 1}, {"n_splits": 3, "embargo": -1}, {"n_splits": 3, "other": 0}],
)
def test_bad_configs_are_rejected(fields: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        PurgedKFoldConfig.model_validate(fields)


def test_report_counts_each_role() -> None:
    report = purged_kfold_report(horizon(10, 2), PurgedKFoldConfig(n_splits=5, embargo=1))
    assert report.n_observations == 10
    assert report.n_folds == 5
    fold = report.folds[2]
    assert (fold.test_start, fold.test_stop) == (4, 6)
    assert (fold.n_test, fold.n_train, fold.n_purged, fold.n_embargoed) == (2, 5, 2, 1)
    data = json.loads(report.canonical_json())
    assert data["version"] == 1
    assert data["config"] == {"embargo": 1, "n_splits": 5}
    same = purged_kfold_report(horizon(10, 2), PurgedKFoldConfig(n_splits=5, embargo=1))
    assert report.digest() == same.digest()


# Properties


@st.composite
def labeled(draw: st.DrawFn) -> LabeledObservations:
    n = draw(st.integers(4, 40))
    steps = draw(st.lists(st.integers(1, 3), min_size=n, max_size=n))
    times = np.cumsum(np.array(steps, dtype=np.int64))
    spans = draw(st.lists(st.integers(0, 6), min_size=n, max_size=n))
    return LabeledObservations(times, times + np.array(spans, dtype=np.int64))


def intervals_meet(obs: LabeledObservations, i: int, j: int) -> bool:
    lower = max(obs.obs_time[i], obs.obs_time[j])
    upper = min(obs.label_end[i], obs.label_end[j])
    return bool(lower < upper)


@settings(deadline=None)
@given(labeled(), st.integers(2, 6), st.integers(0, 4))
def test_purged_kfold_properties(obs: LabeledObservations, k: int, embargo: int) -> None:
    cfg = PurgedKFoldConfig(n_splits=min(k, len(obs)), embargo=embargo)
    error = ""
    try:
        splits = purged_kfold(obs, cfg)
    except ConfigError as exc:
        error = str(exc)
    if error:
        # Long labels can purge every candidate of a fold; that is the only refusal allowed.
        assert "no training observations left" in error
        return
    n = len(obs)
    tests = np.concatenate([s.test for s in splits])
    # Test folds are contiguous, ordered and cover every observation once.
    assert np.array_equal(tests, np.arange(n))
    for split in splits:
        test = split.test
        assert np.array_equal(test, np.arange(test[0], test[-1] + 1))
        roles = np.concatenate([split.train, split.test, split.purged, split.embargoed])
        assert np.array_equal(np.sort(roles), np.arange(n))
        assert split.gap.size == 0
        # No training label interval meets any test label interval.
        for i in split.train:
            assert not any(intervals_meet(obs, int(i), int(j)) for j in test)
        # The embargo: the first `embargo` observations after the fold that survived purging.
        after = [int(i) for i in range(int(test[-1]) + 1, n) if i not in set(split.purged)]
        assert split.embargoed.tolist() == after[:embargo]
        assert not set(split.train) & set(after[:embargo])
