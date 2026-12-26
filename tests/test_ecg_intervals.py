"""Tests for the interval series (P1-19). Every bar and trade here is a hand-built test input."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import polars as pl
import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from systokardia.core.errors import DataError
from systokardia.data.bars import BAR_SCHEMA, DollarBarConfig, build_bars, empty_bars
from systokardia.ecg import (
    DAY_US,
    CalibrationConfig,
    IntervalConfig,
    IntervalSeries,
    UtcRange,
    build_interval_series,
    calibrate_dollar_threshold,
)

SOURCES = {"test/TEST/bars-dollar/2024-06": "ab" * 32}
DOLLAR: dict[str, Any] = {"kind": "dollar", "threshold": 10.0}


def config(**overrides: Any) -> IntervalConfig:
    values: dict[str, Any] = {"variant": "log", "max_pause_s": 100.0, "bars": DOLLAR}
    return IntervalConfig.model_validate(values | overrides)


def one_trade_bars(close_us: Any) -> list[int]:
    """The pauses of bars that hold one trade each: every pause is the whole interval."""
    return [0, *np.diff(close_us).tolist()]


def build(
    close_us: Any, cfg: IntervalConfig | None = None, sources: Any = None, *, synthetic: bool = True
) -> IntervalSeries:
    """A series of one-trade bars."""
    return IntervalSeries(
        close_us,
        one_trade_bars(close_us),
        cfg or config(),
        SOURCES if sources is None else sources,
        synthetic=synthetic,
    )


def series(
    closes_s: list[float], pauses_s: list[float] | None = None, **overrides: Any
) -> IntervalSeries:
    """A series from close times in seconds; ``pauses_s`` lists the longest pause per interval."""
    closes = [round(s * 1_000_000) for s in closes_s]
    if pauses_s is None:
        return build(closes, config(**overrides))
    pauses = [0, *(round(s * 1_000_000) for s in pauses_s)]
    return IntervalSeries(closes, pauses, config(**overrides), SOURCES, synthetic=True)


def bars_table(close_us: list[int], first_index: int = 0) -> pl.DataFrame:
    n = len(close_us)
    data: dict[str, Any] = {spec.name: [1] * n for spec in BAR_SCHEMA.columns}
    data |= {
        "bar_index": list(range(first_index, first_index + n)),
        "start_us": close_us,
        "close_us": close_us,
        "max_pause_us": one_trade_bars(close_us),
    }
    return pl.DataFrame(data).cast(dict(empty_bars().schema))  # type: ignore[arg-type]


# ---------------------------------------------------------------- definition


def test_hand_worked_series() -> None:
    # Closes at 0, 2, 2, 5, 205 (trading stopped for 200 s), 206, 206, 210 seconds.
    s = series([0, 2, 2, 5, 205, 206, 206, 210])
    assert s.interval_s.tolist() == [2.0, 0.0, 3.0, 200.0, 1.0, 0.0, 4.0]
    assert s.close_us.tolist() == [v * 1_000_000 for v in (2, 2, 5, 205, 206, 206, 210)]
    assert s.gap.tolist() == [False, False, False, True, False, False, False]
    assert s.zero.tolist() == [False, True, False, False, False, True, False]
    assert s.segment_id.tolist() == [0, 0, 0, -1, 1, 1, 1]
    assert s.valid.tolist() == [True, False, True, False, True, False, True]
    log = s.log_interval
    assert np.isnan(log).tolist() == [False, True, False, True, False, True, False]
    assert log[[0, 2, 4, 6]].tolist() == [math.log(2), math.log(3), 0.0, math.log(4)]
    counts = s.counts
    assert len(s) == 7
    assert (counts.bars, counts.intervals, counts.gaps, counts.segments) == (8, 7, 1, 2)
    assert (counts.zero_intervals, counts.valid_beats) == (2, 4)
    assert (counts.zero_share, counts.gap_share) == (2 / 7, 1 / 7)
    assert counts.longest_pause_s == 200.0


def test_a_long_bar_without_a_long_pause_is_valid() -> None:
    # The second bar takes 5000 s to fill, but trades never pause for more than 60 s.
    s = series([0, 50, 5050, 5100], [50, 60, 50])
    assert s.gap.tolist() == [False, False, False]
    assert s.segment_id.tolist() == [0, 0, 0]
    assert s.values[1] == math.log(5000)
    assert (s.counts.segments, s.counts.longest_pause_s) == (1, 60.0)


def test_a_long_pause_makes_a_gap_and_ends_the_segment() -> None:
    # The same bar lengths, but trading stops for 4000 s inside the second bar.
    s = series([0, 50, 5050, 5100], [50, 4000, 50])
    assert s.gap.tolist() == [False, True, False]
    assert s.segment_id.tolist() == [0, -1, 1]
    assert math.isnan(s.values[1])
    assert s.interval_s[1] == 5000.0


def test_raw_seconds_keeps_zeros_as_values() -> None:
    s = series([0, 2, 2, 205], variant="raw_seconds")
    assert s.zero.tolist() == [False, True, False]
    assert s.valid.tolist() == [True, True, False]
    assert s.values[:2].tolist() == [2.0, 0.0]
    # The gap keeps its measured length but is not a value.
    assert s.interval_s[2] == 203.0
    assert math.isnan(s.values[2])
    assert s.counts.valid_beats == 2


def test_values_follow_the_variant() -> None:
    log = series([0, 2, 5])
    raw = series([0, 2, 5], variant="raw_seconds")
    assert log.values.tolist() == log.log_interval.tolist()
    assert raw.values.tolist() == [2.0, 3.0]
    assert log.content_hash != raw.content_hash


def test_a_pause_equal_to_the_maximum_is_not_a_gap() -> None:
    s = series([0, 0.1, 0.200001], max_pause_s=0.1)
    assert s.gap.tolist() == [False, True]


def test_consecutive_and_edge_gaps_leave_no_empty_segments() -> None:
    s = series([0, 200, 400, 401, 601])
    assert s.gap.tolist() == [True, True, False, True]
    assert s.segment_id.tolist() == [-1, -1, 0, -1]
    assert s.counts.segments == 1
    only_gaps = series([0, 200])
    assert (only_gaps.counts.segments, only_gaps.counts.valid_beats) == (0, 0)


# ---------------------------------------------------------------- validation


def test_the_series_cannot_be_changed() -> None:
    s = series([0, 2, 5])
    for array in (s.close_us, s.interval_s, s.log_interval, s.gap, s.zero, s.segment_id, s.valid):
        with pytest.raises(ValueError, match="read-only"):
            array[0] = 1
    with pytest.raises(AttributeError):
        s.synthetic = False  # type: ignore[misc]
    with pytest.raises(TypeError):
        s.source_hashes["x"] = "y"  # type: ignore[index]


def test_the_series_does_not_follow_its_input() -> None:
    closes = np.array([0, 5, 9], dtype=np.int64)
    s = build(closes)
    closes[1] = 7
    assert s.interval_s.tolist() == [5e-06, 4e-06]


@pytest.mark.parametrize(
    ("closes", "message"),
    [
        ([5], "at least two bars"),
        ([], "at least two bars"),
        ([3, 2], "go back in time"),
        ([0.5, 1.5], "integer microseconds"),
        ([[1, 2], [3, 4]], "one-dimensional"),
    ],
)
def test_bad_close_times_are_refused(closes: Any, message: str) -> None:
    with pytest.raises(DataError, match=message):
        IntervalSeries(closes, [0, 1], config(), SOURCES, synthetic=True)


@pytest.mark.parametrize(
    ("pauses", "message"),
    [
        ([0, 5, 6], "bar 2 does not fit"),
        ([0, 0, 4], "bar 1 does not fit"),
        ([0, -1, 4], "bar 1 does not fit"),
        ([0, 5], "3 bar close times but 2"),
        ([0.0, 5.0, 4.0], "integer microseconds"),
    ],
)
def test_pauses_that_do_not_fit_are_refused(pauses: Any, message: str) -> None:
    with pytest.raises(DataError, match=message):
        IntervalSeries([0, 5, 9], pauses, config(), SOURCES, synthetic=True)


def test_the_pause_of_the_first_bar_is_not_used() -> None:
    one = IntervalSeries([0, 5, 9], [0, 5, 4], config(), SOURCES, synthetic=True)
    two = IntervalSeries([0, 5, 9], [10**9, 5, 4], config(), SOURCES, synthetic=True)
    assert one.content_hash == two.content_hash
    assert two.counts.gaps == 0


@pytest.mark.parametrize("sources", [{}, {"a": "xyz"}, {"a": "AB" * 32}])
def test_source_hashes_are_required(sources: dict[str, str]) -> None:
    with pytest.raises(DataError, match="source"):
        build([0, 1], sources=sources)


def test_nothing_registered_has_a_default() -> None:
    with pytest.raises(ValidationError) as info:
        IntervalConfig.model_validate({})
    assert {e["loc"][0] for e in info.value.errors()} == {"variant", "max_pause_s", "bars"}
    with pytest.raises(ValidationError) as info:
        CalibrationConfig.model_validate({})
    assert {e["loc"][0] for e in info.value.errors()} == {"target_bars_per_day", "calibration"}


@pytest.mark.parametrize("value", [0.0, -1.0, math.inf, math.nan])
def test_the_maximum_gap_must_be_positive_and_finite(value: float) -> None:
    with pytest.raises(ValidationError):
        config(max_pause_s=value)


def test_time_bars_are_refused() -> None:
    with pytest.raises(ValidationError, match="constant duration"):
        config(bars={"kind": "time", "seconds": 60})


def test_an_unresolved_sign_rule_is_refused() -> None:
    bars = {
        "kind": "tick_imbalance",
        "initial_expected_ticks": 10.0,
        "initial_expected_imbalance": 0.5,
        "ewma_span": 5,
        "min_expected_ticks": 1.0,
        "max_expected_ticks": 100.0,
        "min_abs_imbalance": 0.1,
    }
    with pytest.raises(ValidationError, match="resolved"):
        config(bars=bars)
    assert series([0, 1], bars=bars | {"sign_rule": "tick_rule"}).non_primary


def test_only_dollar_bars_are_primary() -> None:
    assert not series([0, 1]).non_primary
    volume = series([0, 1], bars={"kind": "volume", "threshold": 10.0})
    assert volume.non_primary
    assert volume.report().non_primary


# ---------------------------------------------------------------- bar tables


def test_built_bars_leave_out_the_partial_bar() -> None:
    # Price 1, quantity 5: a bar closes on every second trade; the fifth trade stays open.
    trades = pl.DataFrame(
        {
            "agg_id": [1, 2, 3, 4, 5],
            "price": [1.0] * 5,
            "qty": [5.0] * 5,
            "time_us": [0, 1_000_000, 2_000_000, 4_000_000, 9_000_000],
        }
    )
    bars, report = build_bars([trades], DollarBarConfig(threshold=10.0))
    assert report.partial is not None
    s = build_interval_series(bars, config(), SOURCES, synthetic=True)
    assert s.interval_s.tolist() == [3.0]
    assert s.close_us.tolist() == [4_000_000]


def test_an_outage_is_found_from_the_trades() -> None:
    # Two trades per bar, one trade a second; the exchange is down for 500 s. The pause counts
    # whether it falls inside a bar or between the last trade of a bar and the next one.
    for before_outage in (5, 6):
        times = [t if t < before_outage else t + 500 for t in range(12)]
        frame = pl.DataFrame(
            {
                "agg_id": list(range(12)),
                "price": [1.0] * 12,
                "qty": [5.0] * 12,
                "time_us": [t * 1_000_000 for t in times],
            }
        )
        bars, _ = build_bars([frame], DollarBarConfig(threshold=10.0))
        s = build_interval_series(bars, config(), SOURCES, synthetic=True)
        hit = 1 if before_outage == 5 else 2
        assert s.gap.tolist() == [k == hit for k in range(5)]
        assert s.counts.segments == 2
        assert s.counts.longest_pause_s == 501.0


def test_a_missing_bar_is_refused() -> None:
    whole = bars_table([0, 5, 9, 12], first_index=7)
    assert build_interval_series(whole, config(), SOURCES, synthetic=True).counts.bars == 4
    with pytest.raises(DataError, match="bar_index"):
        build_interval_series(
            whole.filter(pl.col("close_us") != 5), config(), SOURCES, synthetic=True
        )


def test_a_table_that_is_not_bars_is_refused() -> None:
    with pytest.raises(DataError, match="close_us"):
        build_interval_series(pl.DataFrame({"bar_index": [1]}), config(), SOURCES, synthetic=True)
    with pytest.raises(DataError, match="max_pause_us; build the bars again"):
        build_interval_series(
            bars_table([0, 5]).drop("max_pause_us"), config(), SOURCES, synthetic=True
        )
    broken = bars_table([0, 5]).with_columns(close_us=pl.Series([0, None], dtype=pl.Int64))
    with pytest.raises(DataError, match="empty"):
        build_interval_series(broken, config(), SOURCES, synthetic=True)


# ---------------------------------------------------------------- hash and report


def test_the_hash_covers_everything_that_defines_the_series() -> None:
    closes = [0, 2_000_000, 5_000_000]
    base = build(closes)
    assert base.content_hash == build(closes).content_hash
    others = [
        build([0, 2_000_000, 5_000_001]),
        build([1, 2_000_001, 5_000_001]),
        build(closes, sources={"other": "ab" * 32}),
        build(closes, synthetic=False),
        build(closes, config(variant="raw_seconds")),
        build(closes, config(max_pause_s=101.0)),
        build(closes, config(bars={"kind": "dollar", "threshold": 11.0})),
        build(closes, config(bars={"kind": "volume", "threshold": 10.0})),
        IntervalSeries(closes, [0, 2_000_000, 2_999_999], config(), SOURCES, synthetic=True),
    ]
    assert len({base.content_hash, *(o.content_hash for o in others)}) == len(others) + 1


def test_the_hash_does_not_depend_on_the_order_of_the_sources() -> None:
    a, b = {"a": "aa" * 32, "b": "bb" * 32}, {"b": "bb" * 32, "a": "aa" * 32}
    one = build([0, 1], sources=a)
    two = build([0, 1], sources=b)
    assert one.content_hash == two.content_hash


def test_the_report_carries_the_flags_and_counts() -> None:
    s = series([0, 2, 2, 5])
    report = s.report()
    assert report.content_hash == s.content_hash
    assert report.config_hash == s.config.digest()
    assert report.counts == s.counts
    assert report.synthetic
    assert type(report).model_validate_json(report.model_dump_json()) == report


# ---------------------------------------------------------------- properties

steps = st.lists(st.integers(0, 150_000_000), min_size=1, max_size=60)


@given(steps=steps, start=st.integers(0, 10**15), variant=st.sampled_from(["log", "raw_seconds"]))
def test_series_properties(steps: list[int], start: int, variant: str) -> None:
    closes = np.cumsum([start, *steps])
    s = build(closes, config(variant=variant))
    counts = s.counts
    assert (s.interval_s >= 0).all()
    assert counts.bars == counts.intervals + 1 == closes.size
    assert (s.gap == (np.array(steps) > 100_000_000)).all()
    assert ((s.segment_id == -1) == s.gap).all()
    # No value at a gap, and a value everywhere else except log of zero.
    assert (np.isnan(s.values) == ~s.valid).all()
    assert np.isnan(s.values[s.gap]).all()
    expected = ~s.gap & (~s.zero if variant == "log" else True)
    assert (s.valid == expected).all()
    # Segments are numbered without holes and each spans exactly its own closes.
    ids = s.segment_id[~s.gap]
    assert sorted(set(ids.tolist())) == list(range(counts.segments))
    for segment in range(counts.segments):
        where = np.flatnonzero(s.segment_id == segment)
        assert (np.diff(where) == 1).all()
        span = closes[where[-1] + 1] - closes[where[0]]
        assert math.isclose(s.interval_s[where].sum(), span / 1e6, rel_tol=1e-9, abs_tol=1e-9)


@given(steps=steps, cut=st.integers(1, 60))
def test_later_bars_never_change_earlier_beats(steps: list[int], cut: int) -> None:
    closes = np.cumsum([0, *steps])
    cut = min(cut, len(steps))
    whole = build(closes)
    early = build(closes[: cut + 1])
    for name in ("interval_s", "longest_pause_s", "segment_id", "gap", "zero", "valid"):
        assert (getattr(whole, name)[:cut] == getattr(early, name)).all()


# ---------------------------------------------------------------- calibration


def trades(rows: list[tuple[float, float]]) -> pl.DataFrame:
    """Trades of price 1 from (time in days, dollar volume)."""
    return pl.DataFrame(
        {
            "time_us": [round(day * DAY_US) for day, _ in rows],
            "price": [1.0] * len(rows),
            "qty": [value for _, value in rows],
        }
    )


def calibration(start: float, end: float, target: float = 10.0) -> CalibrationConfig:
    return CalibrationConfig(
        target_bars_per_day=target,
        calibration=UtcRange(start_us=round(start * DAY_US), end_us=round(end * DAY_US)),
    )


def test_threshold_is_mean_daily_dollar_volume_over_the_target() -> None:
    # Days 0 to 3 with 100, 200, nothing and 300 dollars: 600 / 4 days / 10 bars = 15.
    rows = [(0.1, 40.0), (0.9, 60.0), (1.5, 200.0), (3.2, 300.0)]
    result = calibrate_dollar_threshold(trades(rows), calibration(0, 4), SOURCES)
    assert result.threshold == 15.0
    assert (result.days, result.trades_used, result.trades_left_out) == (4, 4, 0)
    assert result.dollar_volume == 600.0
    assert result.source_hashes == SOURCES
    assert result.config == calibration(0, 4)
    assert result.bar_config() == DollarBarConfig(threshold=15.0)


def test_empty_days_at_the_edges_count() -> None:
    result = calibrate_dollar_threshold(trades([(1.5, 80.0)]), calibration(0, 4), SOURCES)
    assert result.threshold == 80.0 / 4 / 10


def test_partial_days_at_the_edges_are_left_out() -> None:
    rows = [(0.75, 999.0), (1.5, 100.0), (2.5, 300.0), (3.1, 999.0)]
    result = calibrate_dollar_threshold(trades(rows), calibration(0.5, 3.25), SOURCES)
    assert result.used == UtcRange(start_us=DAY_US, end_us=3 * DAY_US)
    assert (result.days, result.trades_used, result.trades_left_out) == (2, 2, 2)
    assert result.threshold == 400.0 / 2 / 10


def test_a_range_without_a_whole_day_is_refused() -> None:
    with pytest.raises(DataError, match="whole UTC day"):
        calibrate_dollar_threshold(trades([(1.0, 1.0)]), calibration(0.5, 1.5), SOURCES)


def test_trades_outside_the_calibration_range_are_refused() -> None:
    for day in (0.5, 2.0):
        with pytest.raises(DataError, match="outside the calibration range"):
            calibrate_dollar_threshold(trades([(day, 1.0)]), calibration(1, 2), SOURCES)


def test_calibration_must_end_before_the_evaluation_starts() -> None:
    data = trades([(1.5, 100.0)])

    def run(start: float, end: float) -> None:
        evaluation = UtcRange(start_us=round(start * DAY_US), end_us=round(end * DAY_US))
        calibrate_dollar_threshold(data, calibration(1, 3), SOURCES, evaluation=evaluation)

    run(3, 4)
    for start, end in ((2, 4), (0, 2), (1.5, 1.6), (0, 9)):
        with pytest.raises(DataError, match="overlap"):
            run(start, end)
    with pytest.raises(DataError, match="look-ahead"):
        run(0, 1)


def test_calibration_refuses_unusable_input() -> None:
    with pytest.raises(DataError, match="no dollar volume"):
        calibrate_dollar_threshold(trades([]), calibration(0, 1), SOURCES)
    with pytest.raises(DataError, match="price"):
        calibrate_dollar_threshold(pl.DataFrame({"time_us": [1]}), calibration(0, 1), SOURCES)
    with pytest.raises(DataError, match="source"):
        calibrate_dollar_threshold(trades([(0.5, 1.0)]), calibration(0, 1), {})
    bad = trades([(0.5, 1.0)]).with_columns(qty=pl.lit(math.nan))
    with pytest.raises(DataError, match="finite"):
        calibrate_dollar_threshold(bad, calibration(0, 1), SOURCES)
    empty = trades([(0.5, 1.0)]).with_columns(qty=pl.lit(None, dtype=pl.Float64))
    with pytest.raises(DataError, match="empty"):
        calibrate_dollar_threshold(empty, calibration(0, 1), SOURCES)
    for target in (0.0, math.inf):
        with pytest.raises(ValidationError):
            calibration(0, 1, target)
    with pytest.raises(ValidationError, match="after"):
        UtcRange(start_us=5, end_us=5)


@given(
    values=st.lists(st.floats(0.01, 1e6), min_size=1, max_size=30),
    seed=st.randoms(use_true_random=False),
)
def test_threshold_does_not_depend_on_trade_order(values: list[float], seed: Any) -> None:
    rows = [(0.5, v) for v in values]
    shuffled = rows.copy()
    seed.shuffle(shuffled)
    one = calibrate_dollar_threshold(trades(rows), calibration(0, 1), SOURCES)
    two = calibrate_dollar_threshold(trades(shuffled), calibration(0, 1), SOURCES)
    assert one == two
