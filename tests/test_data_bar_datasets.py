"""Tests for bar datasets over a range of months and the ``data bars`` command.

Every trade table here is a tiny hand-built test input, stored in a temporary data home.
"""

from __future__ import annotations

import json
import os
import re
import stat
from pathlib import Path
from typing import Any, Literal

import polars as pl
import pytest
from typer.testing import CliRunner

from systokardia.cli.app import app
from systokardia.core.errors import DataError
from systokardia.data import DataHome
from systokardia.data.bar_datasets import (
    BarBuild,
    bars_dataset_name,
    build_bar_dataset,
    month_range,
    read_trades,
    source_months,
)
from systokardia.data.bars import (
    BAR_SCHEMA,
    BarConfig,
    TickImbalanceBarConfig,
    VolumeBarConfig,
    build_bars,
)
from systokardia.data.canonical import content_hash
from systokardia.data.normalize import ColumnSpec, TableSchema
from systokardia.data.provider import TRADE_SCHEMA
from systokardia.data.store import store_dataset
from systokardia.ledger import Ledger

runner = CliRunner()
PROVIDER, SYMBOL, DATASET = "test-provider", "TESTUSDT", "aggtrades"
JAN = 1_704_067_200_000_000  # 2024-01-01T00:00:00Z, a test input
FEB = 1_706_745_600_000_000  # 2024-02-01T00:00:00Z
MAR = 1_709_251_200_000_000  # 2024-03-01T00:00:00Z

#: Like TRADE_SCHEMA but ``is_buyer_maker`` may be empty, as some sources deliver it.
NULLABLE_SCHEMA = TableSchema(
    name="aggtrades",
    columns=tuple(
        ColumnSpec(name=c.name, kind=c.kind, nullable=c.nullable or c.name == "is_buyer_maker")
        for c in TRADE_SCHEMA.columns
    ),
    sort_key=TRADE_SCHEMA.sort_key,
    id_column=TRADE_SCHEMA.id_column,
    time_column=TRADE_SCHEMA.time_column,
)


def month_trades(
    start_id: int, times: list[int], qtys: list[float], maker: bool | None = False
) -> pl.DataFrame:
    """Trades of one month in TRADE_SCHEMA. Test input."""
    n = len(times)
    return pl.DataFrame(
        {
            "agg_id": list(range(start_id, start_id + n)),
            "price": [10.0 + i for i in range(n)],
            "qty": qtys,
            "first_id": list(range(start_id, start_id + n)),
            "last_id": list(range(start_id, start_id + n)),
            "time_us": times,
            "is_buyer_maker": [maker] * n,
            "is_best_match": [True] * n,
        },
        schema={
            "agg_id": pl.Int64,
            "price": pl.Float64,
            "qty": pl.Float64,
            "first_id": pl.Int64,
            "last_id": pl.Int64,
            "time_us": pl.Int64,
            "is_buyer_maker": pl.Boolean,
            "is_best_match": pl.Boolean,
        },
    )


JAN_TRADES = month_trades(1, [JAN + 10, JAN + 20, FEB - 5], [1.0, 1.0, 1.0])
FEB_TRADES = month_trades(4, [FEB + 1, FEB + 2, FEB + 3], [1.0, 1.0, 0.5])


@pytest.fixture
def home(tmp_path: Path) -> DataHome:
    data_home = DataHome.resolve(tmp_path / "home")
    data_home.ensure()
    return data_home


def seed(
    home: DataHome, frames: dict[str, pl.DataFrame], schema: TableSchema = TRADE_SCHEMA
) -> None:
    with Ledger(home.ledger_path) as ledger:
        for period, frame in frames.items():
            store_dataset(
                home,
                ledger,
                frame,
                schema=schema,
                provider=PROVIDER,
                symbol=SYMBOL,
                dataset=DATASET,
                period=period,
            )


def build(
    home: DataHome,
    config: BarConfig,
    start: str = "2024-01",
    end: str = "2024-02",
    **kw: Any,
) -> BarBuild:
    with Ledger(home.ledger_path) as ledger:
        return build_bar_dataset(
            home,
            ledger,
            provider=PROVIDER,
            symbol=SYMBOL,
            dataset=DATASET,
            start=start,
            end=end,
            config=config,
            **kw,
        )


def test_month_range() -> None:
    assert month_range("2023-11", "2024-02") == ["2023-11", "2023-12", "2024-01", "2024-02"]
    assert month_range("2024-05", "2024-05") == ["2024-05"]
    with pytest.raises(DataError, match="before"):
        month_range("2024-02", "2024-01")
    with pytest.raises(DataError, match="yyyy-mm"):
        month_range("2024-1", "2024-02")


def test_bars_span_month_boundaries_and_are_stored_by_close_month(home: DataHome) -> None:
    seed(home, {"2024-01": JAN_TRADES, "2024-02": FEB_TRADES})
    result = build(home, VolumeBarConfig(threshold=2.0))
    assert result.created
    assert result.name == bars_dataset_name(result.config, result.identity)
    assert result.name.startswith("bars-volume-")
    # Bar 0: two January trades. Bar 1: the last January trade and the first February one,
    # kept whole across the month boundary. Bar 2 would need more than the 1.5 left.
    jan, feb = result.records
    assert (jan.period, jan.row_count, feb.period, feb.row_count) == ("2024-01", 1, "2024-02", 1)
    stored = pl.read_parquet(home.parquet_path(PROVIDER, SYMBOL, result.name, "2024-02"))
    assert stored.row(0, named=True)["start_us"] == FEB - 5
    assert stored.row(0, named=True)["bar_index"] == 1
    assert result.report.partial is not None
    assert result.report.partial.trade_count == 2
    bars = result.records[0].provenance["bars"]
    assert bars["identity"] == result.identity
    assert bars["range"] == {"from": "2024-01", "to": "2024-02"}
    assert [s["period"] for s in bars["sources"]] == ["2024-01", "2024-02"]
    assert bars["report"]["partial"]["trade_count"] == 2
    assert (
        jan.source_hashes[f"{PROVIDER}/{SYMBOL}/{DATASET}/2024-02"]
        == (result.records[1].provenance["bars"]["sources"][1]["content_hash"])
    )
    # The same bars as one in-memory stream of both months.
    whole, _ = build_bars([JAN_TRADES, FEB_TRADES], VolumeBarConfig(threshold=2.0))
    together = pl.concat(
        [
            pl.read_parquet(home.parquet_path(PROVIDER, SYMBOL, result.name, m))
            for m in ("2024-01", "2024-02")
        ]
    )
    assert content_hash(together, BAR_SCHEMA) == content_hash(whole, BAR_SCHEMA)


def test_identity_covers_config_sources_and_range(home: DataHome) -> None:
    seed(home, {"2024-01": JAN_TRADES, "2024-02": FEB_TRADES})
    a = build(home, VolumeBarConfig(threshold=2.0))
    b = build(home, VolumeBarConfig(threshold=3.0))
    c = build(home, VolumeBarConfig(threshold=2.0), end="2024-01")
    assert len({a.identity, b.identity, c.identity}) == 3
    assert len({a.name, b.name, c.name}) == 3


def test_chunk_size_does_not_change_the_dataset(home: DataHome, tmp_path: Path) -> None:
    seed(home, {"2024-01": JAN_TRADES, "2024-02": FEB_TRADES})
    first = build(home, VolumeBarConfig(threshold=2.0), batch_rows=1)
    other = DataHome.resolve(tmp_path / "other")
    other.ensure()
    seed(other, {"2024-01": JAN_TRADES, "2024-02": FEB_TRADES})
    second = build(other, VolumeBarConfig(threshold=2.0), batch_rows=1000)
    assert [r.content_hash for r in first.records] == [r.content_hash for r in second.records]
    assert first.identity == second.identity


def test_a_month_without_closed_bars_gets_an_empty_table(home: DataHome) -> None:
    seed(home, {"2024-01": JAN_TRADES, "2024-02": FEB_TRADES})
    result = build(home, VolumeBarConfig(threshold=4.5))
    assert [r.row_count for r in result.records] == [0, 1]


def test_building_again_returns_the_stored_records(home: DataHome) -> None:
    seed(home, {"2024-01": JAN_TRADES, "2024-02": FEB_TRADES})
    first = build(home, VolumeBarConfig(threshold=2.0))
    again = build(home, VolumeBarConfig(threshold=2.0))
    assert not again.created
    assert again.records == first.records
    assert again.report == first.report


def test_a_partly_stored_dataset_is_refused(home: DataHome) -> None:
    seed(home, {"2024-01": JAN_TRADES, "2024-02": FEB_TRADES})
    first = build(home, VolumeBarConfig(threshold=2.0))
    path = home.parquet_path(PROVIDER, SYMBOL, first.name, "2024-02")
    os.chmod(path, stat.S_IWRITE | stat.S_IREAD)
    path.unlink()
    with pytest.raises(DataError, match="partly stored"):
        build(home, VolumeBarConfig(threshold=2.0))


def test_a_missing_month_is_refused(home: DataHome) -> None:
    seed(home, {"2024-01": JAN_TRADES})
    with pytest.raises(DataError, match="2024-02"):
        build(home, VolumeBarConfig(threshold=2.0))


def test_a_changed_source_file_is_refused(home: DataHome) -> None:
    seed(home, {"2024-01": JAN_TRADES})
    path = home.parquet_path(PROVIDER, SYMBOL, DATASET, "2024-01")
    os.chmod(path, stat.S_IWRITE | stat.S_IREAD)
    path.write_bytes(path.read_bytes() + b"x")
    with pytest.raises(DataError, match="changed"):
        build(home, VolumeBarConfig(threshold=2.0), end="2024-01")


def test_a_cached_file_without_record_is_refused(home: DataHome) -> None:
    seed(home, {"2024-01": JAN_TRADES})
    with Ledger(home.ledger_path) as ledger, pytest.raises(DataError, match="no dataset record"):
        source_months(home, ledger, PROVIDER, SYMBOL, "other", ["2024-01"])


def test_bars_closing_outside_the_range_are_refused(home: DataHome) -> None:
    # A January file holding a March trade: the source is wrong, so the build stops.
    seed(home, {"2024-01": month_trades(1, [JAN + 1, MAR + 1], [1.0, 1.0])})
    with pytest.raises(DataError, match="outside the range"):
        build(home, VolumeBarConfig(threshold=1.0), end="2024-01")


def tick_config(sign_rule: Literal["auto", "buyer_maker", "tick_rule"]) -> TickImbalanceBarConfig:
    return TickImbalanceBarConfig(
        initial_expected_ticks=2.0,
        initial_expected_imbalance=1.0,
        ewma_span=2,
        min_expected_ticks=1.0,
        max_expected_ticks=10.0,
        min_abs_imbalance=0.1,
        sign_rule=sign_rule,
    )


def test_auto_sign_rule_uses_buyer_maker_when_it_is_complete(home: DataHome) -> None:
    seed(home, {"2024-01": JAN_TRADES, "2024-02": FEB_TRADES})
    result = build(home, tick_config("auto"))
    assert result.report.sign_rule == "buyer_maker"
    assert result.records[0].provenance["bars"]["config"]["sign_rule"] == "buyer_maker"


def test_auto_sign_rule_falls_back_to_the_tick_rule(home: DataHome) -> None:
    feb = FEB_TRADES.with_columns(pl.lit(None, dtype=pl.Boolean).alias("is_buyer_maker"))
    seed(home, {"2024-01": JAN_TRADES, "2024-02": feb}, NULLABLE_SCHEMA)
    result = build(home, tick_config("auto"))
    assert result.report.sign_rule == "tick_rule"
    assert isinstance(result.config, TickImbalanceBarConfig)
    assert result.config.sign_rule == "tick_rule"
    with pytest.raises(DataError, match="is_buyer_maker"):
        build(home, tick_config("buyer_maker"))


def test_read_trades_refuses_a_bad_batch_size(home: DataHome) -> None:
    with pytest.raises(DataError, match="batch rows"):
        list(read_trades([], 0))


# ---------------------------------------------------------------- CLI


@pytest.fixture
def cli_home(cli_env: Path) -> DataHome:
    data_home = DataHome.resolve(cli_env / "home")
    data_home.ensure()
    seed(data_home, {"2024-01": JAN_TRADES, "2024-02": FEB_TRADES})
    return data_home


BARS = [
    "data",
    "bars",
    "--dataset",
    f"{PROVIDER}/{SYMBOL}/{DATASET}",
    "--from",
    "2024-01",
    "--to",
    "2024-02",
]


def test_cli_builds_volume_bars(cli_home: DataHome) -> None:
    result = runner.invoke(app, [*BARS, "--kind", "volume", "--threshold", "2"])
    assert result.exit_code == 0, result.output
    assert "bars         2" in result.output
    assert "partial bar  2 trades, not counted as a bar" in result.output
    again = runner.invoke(app, [*BARS, "--kind", "volume", "--threshold", "2"])
    assert again.exit_code == 0, again.output
    assert "already built" in again.output


def test_cli_json_and_time_bars(cli_home: DataHome) -> None:
    result = runner.invoke(app, [*BARS, "--kind", "time", "--seconds", "60", "--json"])
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert data["status"] == "built"
    assert data["dataset"].startswith(f"{PROVIDER}/{SYMBOL}/bars-time-")
    assert data["report"]["gap_count"] >= 1
    assert len(data["records"]) == 2
    text = runner.invoke(app, [*BARS, "--kind", "time", "--seconds", "60"])
    assert "gaps" in text.output


def test_cli_tick_imbalance_from_a_config_file(cli_home: DataHome, cli_env: Path) -> None:
    config = cli_env / "bars.json"
    config.write_text(json.dumps(tick_config("auto").model_dump(mode="json")), encoding="utf-8")
    result = runner.invoke(app, [*BARS, "--config", str(config)])
    assert result.exit_code == 0, result.output
    assert re.search(r"sign rule +buyer_maker", result.output)


@pytest.mark.parametrize(
    ("args", "message"),
    [
        ([], "--kind"),
        (["--kind", "candles"], "unknown bar kind"),
        (["--kind", "volume"], "--threshold"),
        (["--kind", "time", "--threshold", "1"], "--seconds"),
        (["--kind", "time", "--seconds", "7"], "not valid"),
        (["--kind", "tick-imbalance"], "--config"),
        (["--kind", "volume", "--threshold", "1", "--config", "x.json"], "not both"),
        (["--config", "missing.json"], "cannot read"),
    ],
)
def test_cli_refuses_bad_settings(cli_home: DataHome, args: list[str], message: str) -> None:
    result = runner.invoke(app, [*BARS, *args])
    assert result.exit_code == 1
    assert message in result.output


def test_cli_refuses_bad_config_files(cli_home: DataHome, cli_env: Path) -> None:
    listed = cli_env / "list.json"
    listed.write_text("[]", encoding="utf-8")
    result = runner.invoke(app, [*BARS, "--config", str(listed)])
    assert "JSON object" in result.output
    wrong = cli_env / "wrong.json"
    wrong.write_text('{"kind": "volume"}', encoding="utf-8")
    result = runner.invoke(app, [*BARS, "--config", str(wrong)])
    assert "not valid" in result.output


def test_cli_needs_a_ledger(cli_env: Path) -> None:
    result = runner.invoke(app, [*BARS, "--kind", "volume", "--threshold", "2"])
    assert result.exit_code == 1
    assert "no ledger" in result.output
