"""Tests for labeled observations, splits and walk-forward evaluation (P1-08, FR-V1).

Observation times and label ends here are small hand-built integers, test inputs only.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from systokardia.core import ConfigError, DataError
from systokardia.validation import (
    LabeledObservations,
    Split,
    WalkForwardConfig,
    walk_forward,
    walk_forward_report,
)


def returns_like(n: int) -> LabeledObservations:
    """Observations at 0..n-1 whose label ends at the next observation (a return series)."""
    return LabeledObservations.from_next(np.arange(n, dtype=np.int64), last_label_end=n)


def horizon(n: int, h: int) -> LabeledObservations:
    """Observations at 0..n-1 whose label ends ``h`` time units later."""
    times = np.arange(n, dtype=np.int64)
    return LabeledObservations(times, times + h)


def ranges(split: Split) -> tuple[list[int], list[int], list[int]]:
    return split.train.tolist(), split.gap.tolist(), split.test.tolist()


# Labeled observations


def test_from_next_sets_each_label_end_to_the_next_time() -> None:
    obs = LabeledObservations.from_next(np.array([3, 5, 9]), last_label_end=12)
    assert obs.obs_time.tolist() == [3, 5, 9]
    assert obs.label_end.tolist() == [5, 9, 12]
    assert len(obs) == 3


@pytest.mark.parametrize(
    ("times", "ends", "message"),
    [
        ([], [], "at least one observation"),
        ([0, 1], [1], "same length"),
        ([0, 0], [1, 1], "strictly increasing"),
        ([1, 0], [2, 2], "strictly increasing"),
        ([0, 1], [1, 0], "before its observation time"),
        ([[0, 1]], [[1, 2]], "one-dimensional"),
    ],
)
def test_labeled_observations_are_validated(
    times: list[int], ends: list[int], message: str
) -> None:
    with pytest.raises(DataError, match=message):
        LabeledObservations(np.array(times, dtype=np.int64), np.array(ends, dtype=np.int64))


def test_labeled_observations_reject_non_integer_times() -> None:
    with pytest.raises(DataError, match="integer"):
        LabeledObservations(np.array([0.0, 1.0]), np.array([1.0, 2.0]))


def test_from_next_needs_a_last_label_end_after_the_last_time() -> None:
    with pytest.raises(DataError, match="before its observation time"):
        LabeledObservations.from_next(np.array([0, 4]), last_label_end=3)


def test_arrays_are_read_only_copies() -> None:
    times = np.array([0, 1, 2], dtype=np.int64)
    obs = LabeledObservations(times, times + 1)
    times[0] = 99
    assert obs.obs_time[0] == 0
    with pytest.raises(ValueError, match="read-only"):
        obs.obs_time[0] = 5


def test_overlap_uses_half_open_label_intervals() -> None:
    # Label of observation i is the information in (obs_time_i, label_end_i].
    obs = LabeledObservations(np.array([0, 2, 4, 6]), np.array([2, 5, 6, 6]))
    window = (4, 6)  # the information interval (4, 6]
    assert obs.overlapping(np.array([0, 1, 2, 3]), *window).tolist() == [1, 2]


def test_test_window_is_its_first_time_to_its_last_label_end() -> None:
    obs = LabeledObservations(np.array([0, 2, 4, 6]), np.array([3, 9, 5, 7]))
    assert obs.window(np.array([1, 2])) == (2, 9)


# Walk-forward: hand-worked examples


def test_rolling_hand_worked_example() -> None:
    # 10 observations, train 4, gap 1, test 2, step 2:
    # fold 0: train 0-3, gap 4, test 5-6; fold 1: train 2-5, gap 6, test 7-8; 9 is left over.
    cfg = WalkForwardConfig(train_size=4, test_size=2, gap=1)
    splits = walk_forward(returns_like(10), cfg)
    assert [ranges(s) for s in splits] == [
        ([0, 1, 2, 3], [4], [5, 6]),
        ([2, 3, 4, 5], [6], [7, 8]),
    ]
    assert all(s.purged.size == 0 and s.embargoed.size == 0 for s in splits)


def test_anchored_hand_worked_example() -> None:
    cfg = WalkForwardConfig(scheme="anchored", train_size=4, test_size=2, gap=1)
    splits = walk_forward(returns_like(10), cfg)
    assert [ranges(s) for s in splits] == [
        ([0, 1, 2, 3], [4], [5, 6]),
        ([0, 1, 2, 3, 4, 5], [6], [7, 8]),
    ]


def test_step_larger_than_the_test_window_leaves_unused_observations() -> None:
    cfg = WalkForwardConfig(train_size=2, test_size=1, step=3)
    splits = walk_forward(returns_like(9), cfg)
    assert [s.test.tolist() for s in splits] == [[2], [5], [8]]
    assert [s.train.tolist() for s in splits] == [[0, 1], [3, 4], [6, 7]]


def test_return_series_need_no_gap() -> None:
    # A return's label ends at the next observation, which is where the test window starts.
    splits = walk_forward(returns_like(6), WalkForwardConfig(train_size=3, test_size=3))
    assert [ranges(s) for s in splits] == [([0, 1, 2], [], [3, 4, 5])]


def test_gap_shorter_than_the_label_horizon_is_refused() -> None:
    obs = horizon(12, 3)  # label of observation i ends at i + 3
    with pytest.raises(ConfigError, match=r"fold 0.*gap of 2 observations"):
        walk_forward(obs, WalkForwardConfig(train_size=4, test_size=2, gap=1))
    splits = walk_forward(obs, WalkForwardConfig(train_size=4, test_size=2, gap=2))
    assert ranges(splits[0]) == ([0, 1, 2, 3], [4, 5], [6, 7])


def test_too_few_observations_is_refused() -> None:
    with pytest.raises(ConfigError, match="needs at least 7 observations, got 6"):
        walk_forward(returns_like(6), WalkForwardConfig(train_size=4, test_size=2, gap=1))


@pytest.mark.parametrize(
    "fields",
    [
        {"train_size": 0, "test_size": 1},
        {"train_size": 1, "test_size": 0},
        {"train_size": 1, "test_size": 1, "gap": -1},
        {"train_size": 2, "test_size": 2, "step": 1},
        {"train_size": 1, "test_size": 1, "scheme": "expanding"},
        {"train_size": 1, "test_size": 1, "extra": 1},
    ],
)
def test_bad_configs_are_rejected(fields: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        WalkForwardConfig.model_validate(fields)


def test_step_defaults_to_the_test_size() -> None:
    assert WalkForwardConfig(train_size=3, test_size=4).effective_step == 4
    assert WalkForwardConfig(train_size=3, test_size=4, step=6).effective_step == 6


# Report


def test_report_counts_folds_and_observations() -> None:
    cfg = WalkForwardConfig(train_size=4, test_size=2, gap=1)
    report = walk_forward_report(returns_like(10), cfg)
    assert report.n_observations == 10
    assert report.n_folds == 2
    first = report.folds[0]
    assert (first.train_start, first.train_stop) == (0, 4)
    assert (first.gap_start, first.gap_stop) == (4, 5)
    assert (first.test_start, first.test_stop) == (5, 7)
    assert (first.n_train, first.n_gap, first.n_test) == (4, 1, 2)
    assert report.n_tested == 4
    assert report.n_untested_tail == 1
    assert report.n_untested_between == 0


def test_report_is_deterministic_json_with_a_version() -> None:
    cfg = WalkForwardConfig(train_size=2, test_size=1, step=3)
    one = walk_forward_report(returns_like(9), cfg)
    two = walk_forward_report(returns_like(9), cfg)
    assert one.digest() == two.digest()
    data = json.loads(one.canonical_json())
    assert data["version"] == 1
    assert data["config"]["step"] == 3
    assert one.n_untested_between == 4


def test_report_digest_changes_with_the_config() -> None:
    obs = returns_like(20)
    a = walk_forward_report(obs, WalkForwardConfig(train_size=4, test_size=2))
    b = walk_forward_report(obs, WalkForwardConfig(train_size=4, test_size=2, gap=1))
    assert a.digest() != b.digest()


# Properties


@st.composite
def plans(draw: st.DrawFn) -> tuple[LabeledObservations, WalkForwardConfig]:
    h = draw(st.integers(0, 4))
    train = draw(st.integers(1, 15))
    test = draw(st.integers(1, 10))
    gap = draw(st.integers(h, h + 3))
    step = draw(st.integers(test, test + 5))
    scheme = draw(st.sampled_from(["rolling", "anchored"]))
    n = draw(st.integers(train + gap + test, train + gap + test + 60))
    cfg = WalkForwardConfig(scheme=scheme, train_size=train, test_size=test, gap=gap, step=step)
    return horizon(n, h), cfg


@settings(deadline=None)
@given(plans())
def test_walk_forward_properties(plan: tuple[LabeledObservations, WalkForwardConfig]) -> None:
    obs, cfg = plan
    splits = walk_forward(obs, cfg)
    assert splits
    previous_stop = -1
    for split in splits:
        test = split.test
        # Test windows are contiguous, full, disjoint and ordered.
        assert test.size == cfg.test_size
        assert np.array_equal(test, np.arange(test[0], test[-1] + 1))
        assert test[0] > previous_stop
        previous_stop = int(test[-1])
        # Training data and its label horizon end before the test window starts.
        assert split.train.max() < split.gap.min(initial=test[0])
        assert obs.label_end[split.train].max() <= obs.obs_time[test[0]]
        assert split.gap.size == cfg.gap
        if cfg.scheme == "rolling":
            assert split.train.size == cfg.train_size
        else:
            assert split.train[0] == 0
        # No index is in two roles.
        roles = np.concatenate([split.train, split.gap, split.test])
        assert np.unique(roles).size == roles.size
    # Test windows cover the range from the first test start, apart from a short tail.
    report = walk_forward_report(obs, cfg)
    first = int(splits[0].test[0])
    covered = report.n_tested + report.n_untested_between + report.n_untested_tail
    assert covered == len(obs) - first
    assert report.n_untested_tail < cfg.effective_step
    if cfg.effective_step == cfg.test_size:
        assert report.n_untested_between == 0
