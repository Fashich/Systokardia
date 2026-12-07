"""Tests for the aggTrades loader."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from systokardia.core import DataError, file_hash
from systokardia.data import REQUIRED_COLUMNS, USED_COLUMNS, inspect_aggtrades, load_aggtrades

FIXTURE = Path(__file__).parent / "fixtures" / "aggtrades_sample.csv"
HEADER = ",".join(REQUIRED_COLUMNS)


def write_csv(path: Path, rows: list[str], header: str = HEADER) -> Path:
    path.write_text("\n".join([header, *rows]) + "\n", encoding="utf-8")
    return path


def test_fixture_summary_matches_hand_computed_values() -> None:
    report = inspect_aggtrades(FIXTURE)
    assert report.n_trades == 12
    assert report.time_min_ms == 1700000000000
    assert report.time_max_ms == 1700000002600
    assert report.price_min == pytest.approx(100.00)
    assert report.price_max == pytest.approx(100.60)
    assert report.base_volume == pytest.approx(7.75)
    assert report.notional_usd == pytest.approx(777.2875)
    assert report.data_hash == file_hash(FIXTURE)


def test_empty_column_is_reported_not_hidden() -> None:
    report = inspect_aggtrades(FIXTURE)
    assert report.warnings == ("column 'is_buyer_maker' is empty in this file; it is not used",)
    flags = {c.name: (c.used, c.empty) for c in report.columns}
    assert flags["is_buyer_maker"] == (False, True)
    assert flags["price"] == (True, False)
    assert {name for name, (used, _) in flags.items() if used} == set(USED_COLUMNS)


def test_load_returns_typed_columns() -> None:
    frame = load_aggtrades(FIXTURE)
    assert frame.height == 12
    assert frame.columns == list(REQUIRED_COLUMNS)
    assert str(frame["price"].dtype) == "Float64"
    assert str(frame["time_ms"].dtype) == "Int64"


def test_report_is_json_serializable() -> None:
    data = inspect_aggtrades(FIXTURE).to_dict()
    assert json.loads(json.dumps(data))["n_trades"] == 12
    assert data["columns"][0]["name"] == "agg_id"


def test_populated_buyer_maker_column_gives_no_warning(tmp_path: Path) -> None:
    path = write_csv(tmp_path / "t.csv", ["1,10.0,1.0,1,1,1000,true", "2,10.5,2.0,2,2,1001,false"])
    assert inspect_aggtrades(path).warnings == ()


def test_unsorted_time_and_repeated_ids_are_warned(tmp_path: Path) -> None:
    path = write_csv(
        tmp_path / "t.csv",
        ["1,10.0,1.0,1,1,2000,", "1,10.5,2.0,2,2,1000,", "3,10.5,2.0,3,3,3000,"],
    )
    warnings = inspect_aggtrades(path).warnings
    assert any("time_ms is not sorted: 1 decreases" in w for w in warnings)
    assert any("agg_id is not strictly increasing: 1" in w for w in warnings)


def test_missing_file_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(DataError, match="is not a file"):
        load_aggtrades(tmp_path / "nope.csv")


def test_missing_column_is_rejected(tmp_path: Path) -> None:
    path = write_csv(tmp_path / "t.csv", ["1,10.0,1.0"], header="agg_id,price,qty")
    with pytest.raises(DataError, match="missing columns: first_id, last_id, time_ms"):
        load_aggtrades(path)


def test_file_without_trades_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(DataError, match="contains no trades"):
        load_aggtrades(write_csv(tmp_path / "t.csv", []))


@pytest.mark.parametrize(
    "row",
    ["1,0.0,1.0,1,1,1000,", "1,10.0,-1.0,1,1,1000,", "1,-5.0,1.0,1,1,1000,"],
)
def test_non_positive_values_are_rejected(tmp_path: Path, row: str) -> None:
    with pytest.raises(DataError, match="must be positive"):
        load_aggtrades(write_csv(tmp_path / "t.csv", [row]))


def test_missing_values_in_used_columns_are_rejected(tmp_path: Path) -> None:
    with pytest.raises(DataError, match="column 'price' has 1 missing values"):
        load_aggtrades(write_csv(tmp_path / "t.csv", ["1,,1.0,1,1,1000,", "2,10.0,1.0,2,2,1001,"]))


def test_unparseable_numbers_are_rejected(tmp_path: Path) -> None:
    with pytest.raises(DataError, match="cannot parse"):
        load_aggtrades(write_csv(tmp_path / "t.csv", ["1,abc,1.0,1,1,1000,"]))
