"""Tests for the multiple-testing correction (P1-14, FR-V6).

The p-values are hand-written or drawn from seeded streams; none comes from a real study.
"""

from __future__ import annotations

import itertools
import json
from typing import Literal

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from systokardia.core import DataError
from systokardia.core.rng import RunRng
from systokardia.validation import (
    CorrectionConfig,
    CorrectionReport,
    NotComputable,
    correct_p_values,
)

Method = Literal["holm", "benjamini-hochberg"]
METHODS: tuple[Method, ...] = ("holm", "benjamini-hochberg")
p_value_maps = st.dictionaries(
    st.text("abcdefgh", min_size=1, max_size=4), st.floats(0.0, 1.0), min_size=1, max_size=12
)


def correct(p_values: dict[str, float], method: Method, alpha: float = 0.05) -> CorrectionReport:
    result = correct_p_values(p_values, CorrectionConfig(method=method, alpha=alpha))
    assert isinstance(result, CorrectionReport)
    return result


def adjusted(report: CorrectionReport) -> dict[str, float]:
    return {test.name: test.adjusted_p_value for test in report.tests}


def rejected(report: CorrectionReport) -> set[str]:
    return {test.name for test in report.tests if test.rejected}


# Hand-worked examples


def test_holm_by_hand() -> None:
    # Sorted 0.005, 0.01, 0.03, 0.04 times 4, 3, 2, 1: 0.02, 0.03, 0.06, 0.04, then the
    # running maximum lifts the last one to 0.06.
    report = correct({"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.005}, "holm")
    assert adjusted(report) == pytest.approx({"a": 0.03, "b": 0.06, "c": 0.06, "d": 0.02})
    assert rejected(report) == {"a", "d"}
    assert report.n_rejected == 2


def test_benjamini_hochberg_by_hand() -> None:
    # Sorted 0.005, 0.01, 0.03, 0.04 times 4/1, 4/2, 4/3, 4/4: 0.02, 0.02, 0.04, 0.04.
    report = correct({"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.005}, "benjamini-hochberg")
    assert adjusted(report) == pytest.approx({"a": 0.02, "b": 0.04, "c": 0.04, "d": 0.02})
    assert rejected(report) == {"a", "b", "c", "d"}


def test_benjamini_hochberg_steps_up() -> None:
    # Only the largest p-value is under its own line (0.045 <= 0.05), which rejects all four.
    # Holm stops at the first one: 4 * 0.03 = 0.12.
    p_values = {"a": 0.03, "b": 0.035, "c": 0.04, "d": 0.045}
    bh = correct(p_values, "benjamini-hochberg")
    assert adjusted(bh) == pytest.approx(dict.fromkeys(p_values, 0.045))
    assert rejected(bh) == set(p_values)
    assert rejected(correct(p_values, "holm")) == set()


def test_two_primary_hypotheses_with_holm() -> None:
    report = correct({"H1": 0.03, "H2": 0.02}, "holm")
    assert adjusted(report) == pytest.approx({"H1": 0.04, "H2": 0.04})
    assert rejected(report) == {"H1", "H2"}


@pytest.mark.parametrize("method", METHODS)
def test_zero_and_one_stay_in_range(method: Method) -> None:
    report = correct({"zero": 0.0, "one": 1.0, "mid": 0.5}, method)
    values = adjusted(report)
    assert values["zero"] == 0.0
    assert values["one"] == 1.0
    assert rejected(report) == {"zero"}
    assert set(adjusted(correct({"a": 1.0, "b": 1.0}, method)).values()) == {1.0}
    assert set(adjusted(correct({"a": 0.0, "b": 0.0}, method)).values()) == {0.0}


@pytest.mark.parametrize("method", METHODS)
def test_one_test_is_unchanged_and_alpha_is_inclusive(method: Method) -> None:
    report = correct({"only": 0.05}, method)
    assert adjusted(report) == {"only": 0.05}
    assert rejected(report) == {"only"}


# Properties


@pytest.mark.parametrize("method", METHODS)
@settings(max_examples=100, deadline=None)
@given(p_values=p_value_maps)
def test_adjusted_values_keep_the_order(method: Method, p_values: dict[str, float]) -> None:
    tests = sorted(correct(p_values, method).tests, key=lambda test: test.p_value)
    for low, high in itertools.pairwise(tests):
        assert low.adjusted_p_value <= high.adjusted_p_value
        if low.p_value == high.p_value:
            assert low.adjusted_p_value == high.adjusted_p_value
    assert all(test.p_value <= test.adjusted_p_value <= 1.0 for test in tests)


@pytest.mark.parametrize("method", METHODS)
@settings(max_examples=60, deadline=None)
@given(p_values=p_value_maps, data=st.data())
def test_input_order_does_not_matter(
    method: Method, p_values: dict[str, float], data: st.DataObject
) -> None:
    shuffled = dict(data.draw(st.permutations(list(p_values.items()))))
    assert correct(shuffled, method).digest() == correct(p_values, method).digest()


@settings(max_examples=100, deadline=None)
@given(p_values=p_value_maps)
def test_holm_is_never_less_strict(p_values: dict[str, float]) -> None:
    holm = adjusted(correct(p_values, "holm"))
    bh = adjusted(correct(p_values, "benjamini-hochberg"))
    # The two multiply in a different order, so allow for the last digit.
    assert all(holm[name] >= bh[name] * (1.0 - 1e-12) for name in p_values)


def test_error_rate_when_every_null_is_true() -> None:
    # 10 independent uniform p-values, 4000 families. Without correction, 1 - 0.95^10 = 40% of
    # families have a false rejection. BH gives exactly 5% here and Holm slightly less. The
    # binomial sd at 5% is 0.34%, so the bands are about 3 sd.
    draws = RunRng(2026).generator("test-data-p-values").random((4000, 10))
    raw = float((draws <= 0.05).any(axis=1).mean())
    rate = {
        method: float(
            np.mean(
                [
                    correct({str(i): p for i, p in enumerate(row)}, method).n_rejected > 0
                    for row in draws.tolist()
                ]
            )
        )
        for method in METHODS
    }
    assert 0.37 <= raw <= 0.43
    assert 0.04 <= rate["benjamini-hochberg"] <= 0.06
    assert 0.04 <= rate["holm"] <= rate["benjamini-hochberg"]


# Report, not computable and refusals


def test_report_is_versioned_and_sorted_by_name() -> None:
    data = json.loads(correct({"b": 0.2, "a": 0.01}, "holm").canonical_json())
    assert data["version"] == 1
    assert data["config"] == {"alpha": 0.05, "method": "holm"}
    assert data["n_tests"] == 2
    assert [test["name"] for test in data["tests"]] == ["a", "b"]


def test_no_tests_is_not_computable() -> None:
    result = correct_p_values({}, CorrectionConfig(method="holm", alpha=0.05))
    assert result == NotComputable(reason="no p-values to correct")


@pytest.mark.parametrize("value", [-0.01, 1.01, float("nan"), float("inf")])
def test_bad_p_values_are_refused(value: float) -> None:
    with pytest.raises(DataError, match="p-value of bad"):
        correct_p_values({"ok": 0.5, "bad": value}, CorrectionConfig(method="holm", alpha=0.05))


@pytest.mark.parametrize(
    "fields",
    [
        {"method": "holm"},
        {"alpha": 0.05},
        {"method": "none", "alpha": 0.05},
        {"method": "holm", "alpha": 0.0},
        {"method": "holm", "alpha": 1.0},
        {"method": "holm", "alpha": 0.05, "other": 1},
    ],
)
def test_bad_configs_are_rejected(fields: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        CorrectionConfig.model_validate(fields)
