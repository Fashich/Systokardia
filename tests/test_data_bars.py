"""Tests for the bar builders. Every trade table here is a tiny hand-built test input.

The chunked builder is checked against a plain trade-by-trade reference written from the bar
definitions in docs/ARCHITECTURE.md, for every chunking of the same trades.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Any

import polars as pl
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from systokardia.core.errors import DataError
from systokardia.data.bars import (
    BAR_SCHEMA,
    BarBuilder,
    BarConfig,
    DollarBarConfig,
    TickImbalanceBarConfig,
    TimeBarConfig,
    VolumeBarConfig,
    build_bars,
    parse_bar_config,
    resolve_sign_rule,
    suggest_threshold,
)
from systokardia.data.canonical import content_hash
from systokardia.data.normalize import normalize

#: 2024-01-01T00:00:00Z in microseconds. A test input, like every time below.
T0 = 1_704_067_200_000_000
SECOND = 1_000_000
DAY = 86_400 * SECOND

PROPERTY = settings(max_examples=150, deadline=None)


def trades(
    times: list[int],
    prices: list[float],
    qtys: list[float],
    buyer_maker: list[bool | None] | None = None,
    ids: list[int] | None = None,
) -> pl.DataFrame:
    """A trade table in the columns the builders read. Test input."""
    n = len(times)
    return pl.DataFrame(
        {
            "agg_id": ids if ids is not None else list(range(1, n + 1)),
            "price": prices,
            "qty": qtys,
            "time_us": times,
            "is_buyer_maker": buyer_maker if buyer_maker is not None else [False] * n,
        },
        schema={
            "agg_id": pl.Int64,
            "price": pl.Float64,
            "qty": pl.Float64,
            "time_us": pl.Int64,
            "is_buyer_maker": pl.Boolean,
        },
    )


def split(frame: pl.DataFrame, cuts: list[int]) -> list[pl.DataFrame]:
    """``frame`` cut at the given row positions, empty pieces included."""
    points = sorted({min(max(c, 0), frame.height) for c in cuts})
    edges = [0, *points, frame.height]
    return [frame.slice(a, b - a) for a, b in itertools.pairwise(edges)]


def tick_config(**overrides: Any) -> TickImbalanceBarConfig:
    values: dict[str, Any] = {
        "initial_expected_ticks": 4.0,
        "initial_expected_imbalance": 0.5,
        "ewma_span": 3,
        "min_expected_ticks": 1.0,
        "max_expected_ticks": 50.0,
        "min_abs_imbalance": 0.1,
        "sign_rule": "buyer_maker",
    }
    values.update(overrides)
    return TickImbalanceBarConfig(**values)


# ---------------------------------------------------------------- reference implementation


@dataclass
class _Open:
    rows: list[tuple[int, float, float, int]] = field(default_factory=list)
    volume: float = 0.0
    dollar: float = 0.0
    theta: int = 0
    pause: int = 0


def reference(frame: pl.DataFrame, config: BarConfig) -> tuple[list[dict[str, Any]], Any]:
    """Trade-by-trade bars straight from the definitions. Returns bars and the partial bar."""
    bars: list[dict[str, Any]] = []
    bar = _Open()
    last_time: int | None = None
    expected_ticks = expected_imbalance = 0.0
    if isinstance(config, TickImbalanceBarConfig):
        expected_ticks = config.initial_expected_ticks
        expected_imbalance = config.initial_expected_imbalance
    last_price: float | None = None
    last_sign = 0
    bucket: int | None = None

    def close() -> None:
        nonlocal bar
        rows = bar.rows
        bars.append(
            {
                "bar_index": len(bars),
                "start_us": rows[0][0],
                "close_us": rows[-1][0],
                "open": rows[0][1],
                "high": max(r[1] for r in rows),
                "low": min(r[1] for r in rows),
                "close": rows[-1][1],
                "volume": bar.volume,
                "dollar_volume": bar.dollar,
                "trade_count": len(rows),
                "first_agg_id": rows[0][3],
                "last_agg_id": rows[-1][3],
                "max_pause_us": bar.pause,
            }
        )
        bar = _Open()

    for agg_id, price, qty, time_us, maker in frame.select(
        "agg_id", "price", "qty", "time_us", "is_buyer_maker"
    ).iter_rows():
        if isinstance(config, TimeBarConfig):
            this_bucket = time_us // (config.seconds * SECOND)
            if bar.rows and this_bucket != bucket:
                close()
            bucket = this_bucket
        if isinstance(config, TickImbalanceBarConfig):
            if config.sign_rule == "buyer_maker":
                sign = -1 if maker else 1
            else:
                if last_price is not None and price != last_price:
                    last_sign = 1 if price > last_price else -1
                sign = last_sign
                last_price = price
            bar.theta += sign
        if last_time is not None:
            bar.pause = max(bar.pause, time_us - last_time)
        last_time = time_us
        bar.rows.append((time_us, price, qty, agg_id))
        bar.volume += qty
        bar.dollar += price * qty
        if (isinstance(config, VolumeBarConfig) and bar.volume >= config.threshold) or (
            isinstance(config, DollarBarConfig) and bar.dollar >= config.threshold
        ):
            close()
        elif isinstance(config, TickImbalanceBarConfig):
            ticks = min(max(expected_ticks, config.min_expected_ticks), config.max_expected_ticks)
            threshold = ticks * max(abs(expected_imbalance), config.min_abs_imbalance)
            if abs(bar.theta) >= threshold:
                length, theta = len(bar.rows), bar.theta
                close()
                alpha = 2.0 / (config.ewma_span + 1)
                expected_ticks = alpha * length + (1 - alpha) * expected_ticks
                expected_imbalance = alpha * (theta / length) + (1 - alpha) * expected_imbalance
    partial = None
    if bar.rows:
        partial = (len(bar.rows), bar.volume, bar.dollar, bar.rows[0][3], bar.rows[-1][3])
    return bars, partial


# ---------------------------------------------------------------- strategies


@st.composite
def trade_tables(draw: st.DrawFn) -> pl.DataFrame:
    n = draw(st.integers(0, 60))
    steps = draw(st.lists(st.integers(0, 3 * SECOND), min_size=n, max_size=n))
    times, now = [], T0 + draw(st.integers(0, 5 * SECOND))
    for step in steps:
        now += step
        times.append(now)
    # Quarters and eighths add up exactly in binary, so conservation can be checked exactly.
    prices = [p / 4 for p in draw(st.lists(st.integers(1, 40), min_size=n, max_size=n))]
    qtys = [q / 8 for q in draw(st.lists(st.integers(1, 16), min_size=n, max_size=n))]
    makers: list[bool | None] = list(draw(st.lists(st.booleans(), min_size=n, max_size=n)))
    gaps = draw(st.lists(st.integers(1, 3), min_size=n, max_size=n))
    ids, current = [], draw(st.integers(0, 1000))
    for gap in gaps:
        current += gap
        ids.append(current)
    return trades(times, prices, qtys, makers, ids)


configs = st.one_of(
    st.builds(TimeBarConfig, seconds=st.sampled_from([1, 2, 3, 5])),
    st.builds(VolumeBarConfig, threshold=st.sampled_from([0.5, 1.0, 2.5, 6.0])),
    st.builds(DollarBarConfig, threshold=st.sampled_from([1.0, 4.0, 15.0, 40.0])),
    st.builds(
        tick_config,
        initial_expected_ticks=st.sampled_from([1.0, 3.0, 8.0]),
        initial_expected_imbalance=st.sampled_from([0.2, 0.5, 1.0]),
        ewma_span=st.integers(1, 6),
        sign_rule=st.sampled_from(["buyer_maker", "tick_rule"]),
    ),
)


# ---------------------------------------------------------------- properties


@PROPERTY
@given(trade_tables(), configs, st.lists(st.integers(0, 60), max_size=8))
def test_chunked_builder_matches_reference(
    frame: pl.DataFrame, config: BarConfig, cuts: list[int]
) -> None:
    bars, report = build_bars(split(frame, cuts), config)
    expected, partial = reference(frame, config)
    assert bars.to_dicts() == expected
    assert report.bars == len(expected)
    assert report.trades == frame.height
    if partial is None:
        assert report.partial is None
    else:
        assert report.partial is not None
        got = report.partial
        assert (
            got.trade_count,
            got.volume,
            got.dollar_volume,
            got.first_agg_id,
            got.last_agg_id,
        ) == partial


@PROPERTY
@given(trade_tables(), configs, st.lists(st.integers(0, 60), max_size=8))
def test_output_does_not_depend_on_chunking(
    frame: pl.DataFrame, config: BarConfig, cuts: list[int]
) -> None:
    whole, whole_report = build_bars([frame], config)
    chunked, chunked_report = build_bars(split(frame, cuts), config)
    assert chunked.equals(whole)
    assert chunked_report == whole_report
    assert content_hash(chunked, BAR_SCHEMA) == content_hash(whole, BAR_SCHEMA)


@PROPERTY
@given(trade_tables(), configs)
def test_bar_invariants(frame: pl.DataFrame, config: BarConfig) -> None:
    bars, report = build_bars([frame], config)
    partial = report.partial
    # Volume, dollar volume and trades are conserved: every trade is in a bar or the partial.
    total_volume = sum(frame["qty"].to_list())
    total_dollar = sum((frame["price"] * frame["qty"]).to_list())
    assert sum(bars["volume"].to_list()) + (partial.volume if partial else 0.0) == total_volume
    assert (
        sum(bars["dollar_volume"].to_list()) + (partial.dollar_volume if partial else 0.0)
        == total_dollar
    )
    assert sum(bars["trade_count"].to_list()) + (partial.trade_count if partial else 0) == (
        frame.height
    )
    # Bars do not overlap and close times never go back.
    rows = bars.to_dicts()
    for row in rows:
        assert row["start_us"] <= row["close_us"]
        assert row["first_agg_id"] <= row["last_agg_id"]
        assert row["low"] <= min(row["open"], row["close"])
        assert row["high"] >= max(row["open"], row["close"])
    for before, after in itertools.pairwise(rows):
        assert after["start_us"] >= before["close_us"]
        assert after["first_agg_id"] > before["last_agg_id"]
        assert after["close_us"] >= before["close_us"]
        # The longest pause fits in the interval and is at least the mean pause in it.
        interval = after["close_us"] - before["close_us"]
        assert after["max_pause_us"] <= interval <= after["max_pause_us"] * after["trade_count"]
    assert [row["bar_index"] for row in rows] == list(range(len(rows)))
    # Every closed bar reached its threshold.
    if isinstance(config, VolumeBarConfig):
        assert all(row["volume"] >= config.threshold for row in rows)
    if isinstance(config, DollarBarConfig):
        assert all(row["dollar_volume"] >= config.threshold for row in rows)
    if isinstance(config, TimeBarConfig):
        width = config.seconds * SECOND
        assert all(row["start_us"] // width == row["close_us"] // width for row in rows)
        assert len({row["close_us"] // width for row in rows}) == len(rows)


@PROPERTY
@given(trade_tables(), st.sampled_from([1, 2, 5]))
def test_time_bar_gaps_cover_every_empty_bucket(frame: pl.DataFrame, seconds: int) -> None:
    config = TimeBarConfig(seconds=seconds)
    bars, report = build_bars([frame], config)
    width = seconds * SECOND
    used = sorted({t // width for t in frame["time_us"].to_list()})
    empty = sum(b - a - 1 for a, b in itertools.pairwise(used))
    assert report.empty_buckets == empty
    assert report.gap_count == sum(1 for a, b in itertools.pairwise(used) if b > a + 1)
    assert sum(gap.empty_buckets for gap in report.gaps) == empty
    for gap in report.gaps:
        assert gap.start_us % width == 0
        assert gap.end_us - gap.start_us == gap.empty_buckets * width
    assert bars.height == max(len(used) - 1, 0)


# ---------------------------------------------------------------- known answers


def test_volume_bars_known_answer() -> None:
    frame = trades(
        [T0, T0 + 1, T0 + 2, T0 + 3, T0 + 4],
        [10.0, 11.0, 9.0, 10.0, 12.0],
        [1.0, 1.5, 0.5, 2.0, 0.25],
        ids=[7, 8, 9, 10, 11],
    )
    bars, report = build_bars([frame], VolumeBarConfig(threshold=2.0))
    assert bars.select("bar_index", "open", "high", "low", "close", "volume").rows() == [
        (0, 10.0, 11.0, 10.0, 11.0, 2.5),
        (1, 9.0, 10.0, 9.0, 10.0, 2.5),
    ]
    assert bars["dollar_volume"].to_list() == [26.5, 24.5]
    assert bars["first_agg_id"].to_list() == [7, 9]
    assert bars["last_agg_id"].to_list() == [8, 10]
    assert report.partial is not None
    assert report.partial.trade_count == 1
    assert report.partial.volume == 0.25
    assert report.partial.first_agg_id == 11


def test_dollar_bars_known_answer() -> None:
    frame = trades([T0, T0 + 5, T0 + 9], [100.0, 200.0, 50.0], [1.0, 1.0, 4.0])
    bars, report = build_bars([frame], DollarBarConfig(threshold=250.0))
    assert bars.select("start_us", "close_us", "dollar_volume", "trade_count").rows() == [
        (T0, T0 + 5, 300.0, 2),
    ]
    assert report.partial is not None
    assert report.partial.dollar_volume == 200.0


def test_the_longest_pause_counts_the_one_across_the_bar_boundary() -> None:
    # Two trades per bar. Pauses: 3 | 10 1 | 2 6 | and 50 before the trade left over.
    times = [T0 + t for t in (0, 3, 13, 14, 16, 22, 72)]
    frame = trades(times, [1.0] * 7, [1.0] * 7)
    for pieces in ([frame], split(frame, [1, 2, 3, 5])):
        bars, report = build_bars(pieces, VolumeBarConfig(threshold=2.0))
        assert bars["max_pause_us"].to_list() == [3, 10, 6]
        assert report.partial is not None


def test_time_bars_use_utc_clock_boundaries_and_report_gaps() -> None:
    minute = 60 * SECOND
    frame = trades(
        [T0 + 5, T0 + minute - 1, T0 + minute, T0 + 4 * minute + 7, T0 + 4 * minute + 9],
        [1.0, 2.0, 3.0, 4.0, 5.0],
        [1.0, 1.0, 1.0, 1.0, 1.0],
    )
    bars, report = build_bars([frame], TimeBarConfig(seconds=60))
    assert bars.select("start_us", "close_us", "trade_count").rows() == [
        (T0 + 5, T0 + minute - 1, 2),
        (T0 + minute, T0 + minute, 1),
    ]
    assert report.gap_count == 1
    assert report.empty_buckets == 2
    (gap,) = report.gaps
    assert (gap.start_us, gap.end_us) == (T0 + 2 * minute, T0 + 4 * minute)
    # The last minute may still be open when the data ends, so it is never a normal bar.
    assert report.partial is not None
    assert report.partial.trade_count == 2


def test_tick_imbalance_known_answer() -> None:
    # Signs from is_buyer_maker: buyer is maker means the seller was the aggressor, sign -1.
    makers: list[bool | None] = [False, False, True, False, False, False, True, True, False]
    n = len(makers)
    frame = trades([T0 + i for i in range(n)], [1.0] * n, [1.0] * n, makers)
    config = tick_config(
        initial_expected_ticks=2.0,
        initial_expected_imbalance=1.0,
        ewma_span=1,
        min_expected_ticks=1.0,
        max_expected_ticks=10.0,
        min_abs_imbalance=0.1,
    )
    bars, report = build_bars([frame], config)
    # Bar 0: threshold 2 x 1 = 2; signs +1 +1 reach 2 after two trades. Span 1 gives alpha 1,
    # so the expectations become the last bar: 2 ticks, imbalance +1, threshold 2 again.
    # Bar 1: -1 +1 +1 +1 reaches +2 after four trades; expectations 4 ticks, imbalance 0.5,
    # threshold 2. Bar 2: -1 -1 reaches -2 after two trades. One trade is left over.
    assert bars["trade_count"].to_list() == [2, 4, 2]
    assert report.partial is not None
    assert report.partial.trade_count == 1
    assert report.sign_rule == "buyer_maker"


def test_tick_rule_signs() -> None:
    # Prices 5, 5, 6, 6, 5, 5: signs 0, 0, +1, +1, -1, -1. No direction is invented before the
    # first price change.
    frame = trades(
        [T0 + i for i in range(6)],
        [5.0, 5.0, 6.0, 6.0, 5.0, 5.0],
        [1.0] * 6,
        [None] * 6,
    )
    config = tick_config(
        sign_rule="tick_rule",
        initial_expected_ticks=2.0,
        initial_expected_imbalance=1.0,
        ewma_span=1,
    )
    bars, report = build_bars([frame], config)
    # Threshold 2: the running sum is 0, 0, 1, 2, so the bar closes on the fourth trade. Then
    # 4 ticks and imbalance 0.5 give threshold 2 again, and -1 -1 closes the second bar.
    assert bars["trade_count"].to_list() == [4, 2]
    assert report.sign_rule == "tick_rule"
    assert report.partial is None


def test_tick_rule_state_carries_across_chunks() -> None:
    frame = trades([T0 + i for i in range(5)], [5.0, 6.0, 6.0, 6.0, 6.0], [1.0] * 5, [None] * 5)
    config = tick_config(
        sign_rule="tick_rule",
        initial_expected_ticks=3.0,
        initial_expected_imbalance=1.0,
        ewma_span=1,
    )
    whole, _ = build_bars([frame], config)
    pieces, _ = build_bars(split(frame, [1, 2, 3]), config)
    assert whole.equals(pieces)
    assert whole["trade_count"].to_list() == [4]


# ---------------------------------------------------------------- sign rule


def test_buyer_maker_rule_refuses_empty_values() -> None:
    frame = trades([T0, T0 + 1], [1.0, 1.0], [1.0, 1.0], [True, None])
    with pytest.raises(DataError, match="is_buyer_maker"):
        build_bars([frame], tick_config(sign_rule="buyer_maker"))


def test_auto_sign_rule_must_be_resolved_first() -> None:
    config = tick_config(sign_rule="auto")
    with pytest.raises(DataError, match="resolve"):
        BarBuilder(config)
    for nulls, rule in ((True, "tick_rule"), (False, "buyer_maker")):
        resolved = resolve_sign_rule(config, buyer_maker_has_nulls=nulls)
        assert isinstance(resolved, TickImbalanceBarConfig)
        assert resolved.sign_rule == rule
    fixed = tick_config(sign_rule="tick_rule")
    assert resolve_sign_rule(fixed, buyer_maker_has_nulls=False) is fixed
    volume = VolumeBarConfig(threshold=1.0)
    assert resolve_sign_rule(volume, buyer_maker_has_nulls=True) is volume


def test_sign_column_not_needed_for_other_bars() -> None:
    frame = trades([T0, T0 + 1], [1.0, 1.0], [1.0, 1.0]).drop("is_buyer_maker")
    bars, report = build_bars([frame], VolumeBarConfig(threshold=1.0))
    assert bars.height == 2
    assert report.sign_rule is None


# ---------------------------------------------------------------- input checks


@pytest.mark.parametrize(
    ("frame", "message"),
    [
        (trades([T0 + 1, T0], [1.0, 1.0], [1.0, 1.0]), "time"),
        (trades([T0, T0], [1.0, 1.0], [1.0, 1.0], ids=[2, 2]), "agg_id"),
        (trades([T0], [float("nan")], [1.0]), "price"),
        (trades([T0], [0.0], [1.0]), "price"),
        (trades([T0], [1.0], [-1.0]), "qty"),
        (trades([T0], [1.0], [float("inf")]), "qty"),
    ],
)
def test_bad_trades_are_refused(frame: pl.DataFrame, message: str) -> None:
    with pytest.raises(DataError, match=message):
        build_bars([frame], VolumeBarConfig(threshold=1.0))


def test_order_is_checked_across_chunks() -> None:
    first = trades([T0 + 5], [1.0], [0.5], ids=[10])
    later = trades([T0 + 4], [1.0], [0.5], ids=[11])
    with pytest.raises(DataError, match="time"):
        build_bars([first, later], VolumeBarConfig(threshold=5.0))
    with pytest.raises(DataError, match="agg_id"):
        build_bars([first, trades([T0 + 6], [1.0], [0.5], ids=[10])], VolumeBarConfig(threshold=5))


def test_missing_column_is_refused() -> None:
    with pytest.raises(DataError, match="qty"):
        build_bars([trades([T0], [1.0], [1.0]).drop("qty")], VolumeBarConfig(threshold=1.0))


def test_builder_cannot_be_fed_after_finish() -> None:
    builder = BarBuilder(VolumeBarConfig(threshold=1.0))
    builder.finish()
    with pytest.raises(DataError, match="finished"):
        builder.feed(trades([T0], [1.0], [1.0]))


# ---------------------------------------------------------------- configs


def test_configs_hash_their_settings() -> None:
    a, b = DollarBarConfig(threshold=1e6), DollarBarConfig(threshold=2e6)
    assert a.digest() != b.digest()
    assert a.digest() == DollarBarConfig(threshold=1_000_000).digest()
    assert VolumeBarConfig(threshold=1e6).digest() != a.digest()
    assert parse_bar_config({"kind": "dollar", "threshold": 1e6}) == a
    assert parse_bar_config(a.model_dump(mode="json")) == a


@pytest.mark.parametrize(
    "data",
    [
        {"kind": "time", "seconds": 7},
        {"kind": "time", "seconds": 0},
        {"kind": "volume", "threshold": 0},
        {"kind": "dollar", "threshold": float("inf")},
        {"kind": "dollar", "threshold": 1.0, "extra": 1},
        {"kind": "candles"},
        {
            "kind": "tick_imbalance",
            "initial_expected_ticks": 10.0,
            "initial_expected_imbalance": 0.5,
            "ewma_span": 5,
            "min_expected_ticks": 20.0,
            "max_expected_ticks": 10.0,
            "min_abs_imbalance": 0.1,
        },
        {
            "kind": "tick_imbalance",
            "initial_expected_ticks": 10.0,
            "initial_expected_imbalance": 1.5,
            "ewma_span": 5,
            "min_expected_ticks": 1.0,
            "max_expected_ticks": 10.0,
            "min_abs_imbalance": 0.1,
        },
    ],
)
def test_bad_configs_are_refused(data: dict[str, Any]) -> None:
    with pytest.raises((ValidationError, DataError)):
        parse_bar_config(data)


def test_configs_are_frozen() -> None:
    config = VolumeBarConfig(threshold=1.0)
    with pytest.raises(ValidationError):
        config.threshold = 2.0  # type: ignore[misc]


# ---------------------------------------------------------------- output table


def test_bars_follow_the_bar_schema() -> None:
    frame = trades([T0, T0 + 1, T0 + 2], [1.0, 2.0, 3.0], [1.0, 1.0, 1.0])
    bars, _ = build_bars([frame], VolumeBarConfig(threshold=1.0))
    normalized, report = normalize(bars, BAR_SCHEMA)
    assert normalized.equals(bars)
    assert report.duplicate_keys == 0
    assert bars.columns == BAR_SCHEMA.names
    empty, _ = build_bars([], VolumeBarConfig(threshold=1.0))
    assert empty.columns == BAR_SCHEMA.names
    assert empty.height == 0


# ---------------------------------------------------------------- threshold helper


def test_suggest_threshold_known_answer() -> None:
    # Two UTC calendar days, 330 in dollar volume, 6 in volume, 4 trades: test input.
    frame = trades(
        [T0, T0 + 10, T0 + DAY + 5, T0 + DAY + 6], [10.0, 20.0, 100.0, 50.0], [1.0, 1.0, 2.0, 2.0]
    )
    assert suggest_threshold(frame, 10.0) == 16.5
    assert suggest_threshold(frame, 2.0, measure="volume") == 1.5
    assert suggest_threshold(frame, 1.0, measure="ticks") == 2.0


def test_suggest_threshold_counts_empty_days_in_the_segment() -> None:
    frame = trades([T0, T0 + 2 * DAY], [1.0, 1.0], [3.0, 3.0])
    assert suggest_threshold(frame, 1.0, measure="volume") == 2.0


@pytest.mark.parametrize("target", [0.0, -1.0, float("nan")])
def test_suggest_threshold_refuses_bad_targets(target: float) -> None:
    with pytest.raises(DataError, match="target"):
        suggest_threshold(trades([T0], [1.0], [1.0]), target)


def test_suggest_threshold_refuses_an_empty_segment() -> None:
    with pytest.raises(DataError, match="empty"):
        suggest_threshold(trades([], [], []), 1.0)
