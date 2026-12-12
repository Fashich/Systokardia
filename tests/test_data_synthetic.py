"""Tests for the synthetic generators and synthetic datasets (FR-D4, ADR 0009 decision 6).

Every generated value here is synthetic test data. Tolerances come from the spread of each
estimator over fixed seeds, measured once with these generators and the stream used below:

- Hurst, aggregated-variance estimator, n = 2**14, block sizes 1 to 128, 100 seeds: for H 0.3 to
  0.7 the error sd was 0.011 to 0.013 and the largest error 0.039, so 0.05 is about 4 sd. For
  H = 0.9 the estimator is biased down (mean error -0.035, largest 0.071), a known property of
  aggregated variance at high H, so the tolerance there is 0.1.
- ACD(1,1) with omega 0.1, alpha 0.1, beta 0.8, n = 50000, 60 seeds: relative error of the mean
  sd 0.009 (largest 0.025), tolerance 0.05; lag-1 autocorrelation error sd 0.007 (largest
  0.020) against the ARMA(1,1) value 0.14, tolerance 0.03.
- Break positions, n = 2000, CUSUM argmax, 200 seeds: a one-sd mean shift was located with error
  sd 7.5 (99th percentile 35, largest 48), tolerance 60; a doubling of sd with error sd 16 (99th
  percentile 70, largest 92), tolerance 120. The locator has heavy tails, so the tolerances sit
  above the largest error seen rather than at a multiple of the sd.
- Zero edge, 250 observations by 2000 strategies, 60 seeds: share of |t| > 1.96 differed from
  0.05 by at most 0.0135 (sd 0.005), tolerance 0.02.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import polars as pl
import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from systokardia.cli.app import app
from systokardia.core import ConfigError, DataError
from systokardia.core.rng import RunRng
from systokardia.data import DataHome
from systokardia.data.bar_datasets import build_bar_dataset
from systokardia.data.bars import TimeBarConfig
from systokardia.data.provider import TRADE_SCHEMA
from systokardia.data.publication import check_exportable, is_synthetic
from systokardia.data.synthetic import (
    GENERATOR_VERSION,
    PROVIDER,
    SyntheticConfig,
    acd_durations,
    build_synthetic_dataset,
    fgn,
    piecewise_normal,
    synthetic_trades,
    zero_edge_returns,
)
from systokardia.ledger import DatasetInput, Ledger
from systokardia.runs import DEFAULT_RUNNERS, verify_run
from systokardia.runs.known_answers import ZeroEdgeConfig, record_zero_edge

NOW = datetime(2026, 12, 12, 9, 0, tzinfo=UTC)
FloatArray = npt.NDArray[np.float64]
runner = CliRunner()


def gen(seed: int, name: str = "test") -> np.random.Generator:
    return RunRng(seed).generator(name)


def hurst_aggregated_variance(x: FloatArray) -> float:
    """Slope of log var(block sums) on log block size, halved. Var of a sum of m is m**2H."""
    sizes = [2**i for i in range(8)]
    variances = []
    for m in sizes:
        k = x.size // m
        variances.append(float(x[: k * m].reshape(k, m).sum(axis=1).var()))
    return float(np.polyfit(np.log(sizes), np.log(variances), 1)[0]) / 2


def lag1(x: FloatArray) -> float:
    c = x - x.mean()
    return float(c[1:] @ c[:-1] / (c @ c))


def cusum_argmax(x: FloatArray) -> int:
    c = np.cumsum(x - x.mean())
    return int(np.argmax(np.abs(c[:-1]))) + 1


@pytest.fixture
def home(tmp_path: Path) -> DataHome:
    return DataHome.resolve(tmp_path / "home")


@pytest.fixture
def ledger(tmp_path: Path) -> Iterator[Ledger]:
    with Ledger(tmp_path / "ledger.sqlite3") as handle:
        yield handle


# ---------------------------------------------------------------- fractional Gaussian noise


@pytest.mark.parametrize(
    ("hurst", "tolerance"), [(0.3, 0.05), (0.5, 0.05), (0.7, 0.05), (0.9, 0.1)]
)
def test_fgn_recovers_its_hurst_exponent(hurst: float, tolerance: float) -> None:
    for seed in range(10):
        x = fgn(2**14, hurst, 1.0, gen(seed))
        assert abs(hurst_aggregated_variance(x) - hurst) <= tolerance, seed


def test_fgn_is_seeded_and_scaled() -> None:
    a = fgn(1024, 0.7, 2.0, gen(1))
    assert a.shape == (1024,)
    assert np.array_equal(a, fgn(1024, 0.7, 2.0, gen(1)))
    assert not np.array_equal(a, fgn(1024, 0.7, 2.0, gen(2)))
    assert np.allclose(fgn(1024, 0.7, 2.0, gen(1)), 2.0 * fgn(1024, 0.7, 1.0, gen(1)))


def test_fgn_with_half_is_white_noise() -> None:
    assert abs(lag1(fgn(2**14, 0.5, 1.0, gen(3)))) < 0.05


@pytest.mark.parametrize(
    ("n", "hurst", "sigma"), [(1, 0.5, 1.0), (8, 0.0, 1.0), (8, 1.0, 1.0), (8, 0.5, 0.0)]
)
def test_fgn_refuses_bad_parameters(n: int, hurst: float, sigma: float) -> None:
    with pytest.raises(ConfigError):
        fgn(n, hurst, sigma, gen(0))


# ---------------------------------------------------------------- ACD durations


def test_acd_recovers_mean_and_clustering() -> None:
    omega, alpha, beta = 0.1, 0.1, 0.8
    mean = omega / (1 - alpha - beta)
    rho = alpha * (1 - alpha * beta - beta**2) / (1 - 2 * alpha * beta - beta**2)
    for seed in range(5):
        x = acd_durations(50_000, omega, alpha, beta, gen(seed))
        assert x.min() > 0
        assert abs(x.mean() / mean - 1) <= 0.05, seed
        assert abs(lag1(x) - rho) <= 0.03, seed


def test_acd_without_memory_is_iid_exponential() -> None:
    x = acd_durations(50_000, 2.0, 0.0, 0.0, gen(4))
    assert abs(x.mean() / 2.0 - 1) <= 0.05
    assert abs(lag1(x)) < 0.02


@pytest.mark.parametrize(
    ("omega", "alpha", "beta"), [(0.0, 0.1, 0.1), (1.0, -0.1, 0.1), (1.0, 0.5, 0.5)]
)
def test_acd_refuses_bad_parameters(omega: float, alpha: float, beta: float) -> None:
    with pytest.raises(ConfigError):
        acd_durations(100, omega, alpha, beta, gen(0))


# ---------------------------------------------------------------- planted breaks


def test_a_planted_mean_break_is_found_where_it_was_planted() -> None:
    segments = [(0, 0.0, 1.0), (1200, 1.0, 1.0)]
    for seed in range(10):
        x = piecewise_normal(2000, segments, gen(seed))
        assert abs(cusum_argmax(x) - 1200) <= 60, seed


def test_a_planted_variance_break_is_found_where_it_was_planted() -> None:
    segments = [(0, 0.0, 1.0), (800, 0.0, 2.0)]
    for seed in range(10):
        x = piecewise_normal(2000, segments, gen(seed))
        assert abs(cusum_argmax((x - x.mean()) ** 2) - 800) <= 120, seed


def test_piecewise_segments_have_their_parameters() -> None:
    x = piecewise_normal(30_000, [(0, 5.0, 1.0), (10_000, -5.0, 3.0), (20_000, 0.0, 0.5)], gen(5))
    for part, mean, sd in (
        (x[:10_000], 5.0, 1.0),
        (x[10_000:20_000], -5.0, 3.0),
        (x[20_000:], 0.0, 0.5),
    ):
        assert abs(part.mean() - mean) < 0.1
        assert abs(part.std() / sd - 1) < 0.05


@pytest.mark.parametrize(
    "segments",
    [
        [],
        [(1, 0.0, 1.0)],
        [(0, 0.0, 1.0), (0, 1.0, 1.0)],
        [(0, 0.0, 1.0), (100, 0.0, 1.0)],
        [(0, 0.0, 0.0)],
    ],
)
def test_piecewise_refuses_bad_segments(segments: list[tuple[int, float, float]]) -> None:
    with pytest.raises(ConfigError):
        piecewise_normal(100, segments, gen(0))


# ---------------------------------------------------------------- zero edge


def test_zero_edge_strategies_are_significant_at_the_nominal_rate() -> None:
    for seed in range(5):
        r = zero_edge_returns(250, 2000, 0.01, gen(seed))
        assert r.shape == (250, 2000)
        t = r.mean(axis=0) / (r.std(axis=0, ddof=1) / np.sqrt(250))
        assert abs(float(np.mean(np.abs(t) > 1.96)) - 0.05) <= 0.02, seed


def test_zero_edge_known_answer_run_is_recorded_and_verifies(
    ledger: Ledger, home: DataHome
) -> None:
    config = ZeroEdgeConfig(n_obs=250, n_strategies=200, sigma=0.01)
    record = record_zero_edge(ledger, config, seed=9, now=NOW)
    assert (record.run_kind, record.family, record.counted) == (
        "known_answer",
        "ka-zero-edge",
        False,
    )
    assert record.kind == "synthetic-zero-edge"
    assert record.metrics["strategies"] == 200
    assert "synthetic-zero-edge" in DEFAULT_RUNNERS.kinds()
    report = verify_run(ledger, record.run_id, home=home, now=NOW, code_version=record.code_version)
    assert report.outcome == "pass"
    assert ledger.trial_count("ka-zero-edge") == 0


# ---------------------------------------------------------------- trades


def test_trades_follow_the_mapping_rules() -> None:
    times = np.array([10, 20, 20, 35], dtype=np.int64)
    increments = np.array([0.01, -0.02, 0.0, 0.03])
    trades = synthetic_trades(times, increments, 100.0)
    assert trades.columns == TRADE_SCHEMA.names
    assert trades["agg_id"].to_list() == [1, 2, 3, 4]
    assert trades["first_id"].to_list() == trades["last_id"].to_list() == [1, 2, 3, 4]
    assert trades["time_us"].to_list() == [10, 20, 20, 35]
    assert np.allclose(trades["price"].to_numpy(), 100.0 * np.exp(np.cumsum(increments)))
    assert trades["qty"].to_list() == [1.0] * 4
    # Up: the buyer took liquidity. Down: the seller did. Unchanged: the previous side repeats.
    assert trades["is_buyer_maker"].to_list() == [False, True, True, False]
    assert trades["is_best_match"].null_count() == 4


def test_trades_refuse_bad_inputs() -> None:
    with pytest.raises(DataError, match="same length"):
        synthetic_trades(np.array([1, 2]), np.array([0.1]), 100.0)
    with pytest.raises(DataError, match="non-decreasing"):
        synthetic_trades(np.array([2, 1]), np.array([0.1, 0.1]), 100.0)
    with pytest.raises(DataError, match="p0"):
        synthetic_trades(np.array([1]), np.array([0.1]), 0.0)


# ---------------------------------------------------------------- configs and datasets


def config_data(**overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "seed": 7,
        "start": "2024-01-31T23:00:00Z",
        "n": 3000,
        "times": {"kind": "fixed", "seconds": 2.0},
        "prices": {"kind": "fgn", "hurst": 0.7, "sigma": 0.001},
    }
    data.update(overrides)
    return data


def test_config_is_closed_and_hashable() -> None:
    config = SyntheticConfig.model_validate(config_data())
    assert config.version == GENERATOR_VERSION
    assert config.symbol == "SYNTH"
    assert config.digest() == SyntheticConfig.model_validate(config_data()).digest()
    assert config.dataset_name() == f"synthetic-fgn-{config.digest()[:8]}"
    for bad in (
        {"extra": 1},
        {"start": "2024-01-01"},
        {"n": 1},
        {"times": {"kind": "acd", "omega": 1.0, "alpha": 0.6, "beta": 0.5}},
        {"prices": {"kind": "breaks", "segments": [{"start": 5, "mean": 0.0, "sd": 1.0}]}},
        {"prices": {"kind": "fgn", "hurst": 1.2, "sigma": 0.001}},
    ):
        with pytest.raises(ValidationError):
            SyntheticConfig.model_validate(config_data(**bad))


def test_build_stores_per_month_marked_synthetic(ledger: Ledger, home: DataHome) -> None:
    config = SyntheticConfig.model_validate(config_data())
    built = build_synthetic_dataset(home, ledger, config, now=NOW)
    assert built.created
    assert [r.period for r in built.records] == ["2024-01", "2024-02"]
    assert sum(r.row_count for r in built.records) == 3000
    for record in built.records:
        assert record.synthetic is True
        assert (record.provider, record.symbol) == (PROVIDER, "SYNTH")
        assert record.dataset.startswith("synthetic-")
        meta = record.provenance["synthetic"]
        assert meta["config_hash"] == config.digest()
        assert (meta["generator_version"], meta["seed"]) == (GENERATOR_VERSION, 7)
        assert meta["truth"]["prices"] == {"kind": "fgn", "hurst": 0.7, "sigma": 0.001}
    again = build_synthetic_dataset(home, ledger, config, now=NOW)
    assert not again.created
    assert again.records == built.records


def test_breaks_truth_carries_index_and_time(ledger: Ledger, home: DataHome) -> None:
    config = SyntheticConfig.model_validate(
        config_data(
            n=100,
            start="2024-03-01T00:00:00Z",
            prices={
                "kind": "breaks",
                "segments": [
                    {"start": 0, "mean": 0.0, "sd": 0.001},
                    {"start": 40, "mean": 0.0, "sd": 0.003},
                ],
            },
        )
    )
    (record,) = build_synthetic_dataset(home, ledger, config, now=NOW).records
    (brk,) = record.provenance["synthetic"]["truth"]["prices"]["breaks"]
    start_us = int(datetime(2024, 3, 1, tzinfo=UTC).timestamp() * 1_000_000)
    assert brk == {"index": 40, "time_us": start_us + 40 * 2_000_000}


def test_acd_times_feed_the_bar_builders(ledger: Ledger, home: DataHome) -> None:
    config = SyntheticConfig.model_validate(
        config_data(
            start="2024-01-01T00:00:00Z",
            times={"kind": "acd", "omega": 0.1, "alpha": 0.1, "beta": 0.8},
        )
    )
    built = build_synthetic_dataset(home, ledger, config, now=NOW)
    (record,) = built.records
    frame = pl.read_parquet(home.parquet_path(PROVIDER, "SYNTH", record.dataset, "2024-01"))
    assert frame["time_us"].is_sorted()
    assert record.provenance["synthetic"]["truth"]["times"]["mean_duration_s"] == pytest.approx(1.0)
    bars = build_bar_dataset(
        home,
        ledger,
        provider=PROVIDER,
        symbol="SYNTH",
        dataset=record.dataset,
        start="2024-01",
        end="2024-01",
        config=TimeBarConfig(seconds=60),
        now=NOW,
    )
    assert bars.name.startswith("synthetic-bars-")
    assert all(r.synthetic for r in bars.records)
    assert all(not check_exportable_ok(r) for r in bars.records)


def check_exportable_ok(record: Any) -> bool:
    try:
        check_exportable(record)
    except DataError:
        return False
    return True


# ---------------------------------------------------------------- ledger record and guard


def dataset_input(**overrides: Any) -> DatasetInput:
    values: dict[str, Any] = {
        "provider": "test",
        "symbol": "TESTUSDT",
        "dataset": "trades",
        "period": "2024-01",
        "file_hash": "a" * 64,
        "content_hash": "b" * 64,
        "row_count": 1,
        "table_schema": {},
        "normalization_version": 1,
        "report": {},
    }
    values.update(overrides)
    return DatasetInput(**values)


@pytest.mark.parametrize(
    "overrides",
    [
        {"provider": "synthetic", "dataset": "synthetic-x"},
        {"synthetic": True},
        {"synthetic": True, "provider": "synthetic"},
        {"dataset": "synthetic-x"},
    ],
)
def test_synthetic_flag_provider_and_name_must_agree(overrides: dict[str, Any]) -> None:
    with pytest.raises(ValidationError, match="synthetic"):
        dataset_input(**overrides)


def test_real_records_keep_their_bytes(ledger: Ledger) -> None:
    record = ledger.record_dataset(dataset_input(), now=NOW)
    assert record.synthetic is False
    raw = ledger._conn.execute(  # the stored manifest, as hashed into the chain
        "SELECT manifest_json FROM datasets WHERE dataset_id = ?", (record.dataset_id,)
    ).fetchone()[0]
    assert "synthetic" not in json.loads(raw)
    marked = ledger.record_dataset(
        dataset_input(provider="synthetic", dataset="synthetic-x", synthetic=True), now=NOW
    )
    assert marked.synthetic is True
    assert ledger.get_dataset(marked.dataset_id).synthetic is True
    assert ledger.verify_chain() == []


def test_export_static_refuses_synthetic_datasets(ledger: Ledger) -> None:
    real = ledger.record_dataset(dataset_input(provider="binance-vision"), now=NOW)
    fake = ledger.record_dataset(
        dataset_input(provider="synthetic", dataset="synthetic-x", synthetic=True), now=NOW
    )
    assert (is_synthetic(real), is_synthetic(fake)) == (False, True)
    check_exportable(real)
    with pytest.raises(DataError, match="synthetic"):
        check_exportable(fake)


# ---------------------------------------------------------------- CLI


@pytest.mark.usefixtures("cli_env")
def test_cli_builds_a_synthetic_dataset_with_a_warning(tmp_path: Path) -> None:
    path = tmp_path / "synthetic.json"
    path.write_text(json.dumps(config_data(n=50, start="2024-05-01T00:00:00Z")), encoding="utf-8")
    result = runner.invoke(app, ["data", "synthetic", "--config", str(path)])
    assert result.exit_code == 0, result.output
    assert "warning: synthetic data" in result.output
    assert "synthetic/SYNTH/synthetic-fgn-" in result.output
    again = runner.invoke(app, ["data", "synthetic", "--config", str(path), "--json"])
    payload = json.loads(again.output)
    assert payload["created"] is False
    assert payload["synthetic"] is True
    assert payload["records"][0]["synthetic"] is True
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(config_data(n=1)), encoding="utf-8")
    refused = runner.invoke(app, ["data", "synthetic", "--config", str(bad)])
    assert refused.exit_code == 1


def test_a_partly_stored_dataset_is_refused(ledger: Ledger, home: DataHome) -> None:
    config = SyntheticConfig.model_validate(config_data())
    built = build_synthetic_dataset(home, ledger, config, now=NOW)
    path = home.parquet_path(PROVIDER, "SYNTH", built.name, "2024-02")
    path.chmod(0o644)
    path.unlink()
    with pytest.raises(DataError, match="partly stored"):
        build_synthetic_dataset(home, ledger, config, now=NOW)


@pytest.mark.parametrize(
    ("n_obs", "n_strategies", "sigma"), [(1, 5, 1.0), (5, 0, 1.0), (5, 5, 0.0)]
)
def test_zero_edge_refuses_bad_sizes(n_obs: int, n_strategies: int, sigma: float) -> None:
    with pytest.raises(ConfigError):
        zero_edge_returns(n_obs, n_strategies, sigma, gen(0))
