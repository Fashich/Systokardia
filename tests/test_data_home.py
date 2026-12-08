"""Tests for the data home: resolution, validation and layout (ADR 0007 section 2)."""

from __future__ import annotations

from pathlib import Path

import pytest

from systokardia.core import DataError
from systokardia.core.names import check_name, check_period
from systokardia.data import HOME_ENV, DataHome, default_home


@pytest.mark.parametrize(
    ("platform", "env", "expected"),
    [
        ("win32", {"LOCALAPPDATA": "C:/Users/u/AppData/Local"}, "C:/Users/u/AppData/Local"),
        ("darwin", {}, "~/Library/Application Support"),
        ("linux", {"XDG_DATA_HOME": "/xdg"}, "/xdg"),
        ("linux", {}, "~/.local/share"),
    ],
)
def test_default_home_follows_the_platform(
    platform: str, env: dict[str, str], expected: str
) -> None:
    home = default_home(platform=platform, env=env)
    assert home == Path(expected).expanduser() / "Systokardia"


def test_default_home_on_windows_without_localappdata() -> None:
    home = default_home(platform="win32", env={})
    assert home == Path("~/AppData/Local").expanduser() / "Systokardia"


def test_explicit_home_wins_over_the_environment(tmp_path: Path) -> None:
    explicit = tmp_path / "explicit"
    home = DataHome.resolve(explicit, env={HOME_ENV: str(tmp_path / "env")})
    assert home.root == explicit.resolve()


def test_environment_wins_over_the_default(tmp_path: Path) -> None:
    home = DataHome.resolve(env={HOME_ENV: str(tmp_path / "env")})
    assert home.root == (tmp_path / "env").resolve()


def test_default_is_used_without_explicit_or_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("systokardia.data.home.default_home", lambda: tmp_path / "default")
    assert DataHome.resolve(env={}).root == (tmp_path / "default").resolve()


def test_layout(tmp_path: Path) -> None:
    home = DataHome.resolve(tmp_path)
    assert home.ledger_path == home.root / "ledger.sqlite"
    assert home.raw_dir == home.root / "raw"
    assert home.parquet_dir == home.root / "parquet"
    assert home.results_dir == home.root / "results"
    path = home.parquet_path("binance", "BTCUSDT", "aggtrades", "2025-01")
    assert path == home.root / "parquet" / "binance" / "BTCUSDT" / "aggtrades" / "2025-01.parquet"


def test_ensure_creates_the_layout(tmp_path: Path) -> None:
    home = DataHome.resolve(tmp_path / "home")
    home.ensure()
    for directory in (home.raw_dir, home.parquet_dir, home.results_dir):
        assert directory.is_dir()


def test_home_inside_a_git_work_tree_is_refused(tmp_path: Path) -> None:
    (tmp_path / "repo" / ".git").mkdir(parents=True)
    with pytest.raises(DataError, match="inside a git work tree"):
        DataHome.resolve(tmp_path / "repo" / "cache")


def test_home_that_is_a_file_is_refused(tmp_path: Path) -> None:
    target = tmp_path / "file"
    target.write_text("x", encoding="utf-8")
    with pytest.raises(DataError, match="not a directory"):
        DataHome.resolve(target)


@pytest.mark.parametrize(
    "value", ["", "..", ".hidden", "a/b", "a\\b", "BTC USDT", "x" * 65, "ä", "a.b", "-a"]
)
def test_unsafe_names_are_refused(value: str) -> None:
    with pytest.raises(DataError, match="provider"):
        check_name("provider", value)


@pytest.mark.parametrize("value", ["binance", "BTCUSDT", "agg_trades", "ecb-fx", "x" * 64])
def test_safe_names_pass(value: str) -> None:
    assert check_name("symbol", value) == value


@pytest.mark.parametrize("value", ["2025-1", "2025-13", "2025-00", "25-01", "2025-01-01", "../01"])
def test_bad_periods_are_refused(value: str) -> None:
    with pytest.raises(DataError, match="period"):
        check_period(value)


def test_parquet_path_validates_every_part(tmp_path: Path) -> None:
    home = DataHome.resolve(tmp_path)
    with pytest.raises(DataError, match="symbol"):
        home.parquet_path("binance", "../etc", "aggtrades", "2025-01")
    with pytest.raises(DataError, match="period"):
        home.parquet_path("binance", "BTCUSDT", "aggtrades", "2025-1")


def test_listing_finds_only_well_formed_files(tmp_path: Path) -> None:
    home = DataHome.resolve(tmp_path)
    good = home.parquet_path("binance", "BTCUSDT", "aggtrades", "2025-02")
    first = home.parquet_path("binance", "BTCUSDT", "aggtrades", "2025-01")
    for path in (good, first):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"test")
    (good.parent / "notes.txt").write_text("ignored", encoding="utf-8")
    (good.parent / ".2025-03.parquet.tmp").write_bytes(b"partial")
    (home.parquet_dir / "stray.parquet").write_bytes(b"ignored")
    files = home.list_parquet()
    assert [(f.provider, f.symbol, f.dataset, f.period) for f in files] == [
        ("binance", "BTCUSDT", "aggtrades", "2025-01"),
        ("binance", "BTCUSDT", "aggtrades", "2025-02"),
    ]
    assert files[0].path == first
    assert home.dataset_files("binance", "BTCUSDT", "aggtrades") == [first, good]


def test_listing_an_empty_home(tmp_path: Path) -> None:
    home = DataHome.resolve(tmp_path)
    assert home.list_parquet() == []
    assert home.dataset_files("binance", "BTCUSDT", "aggtrades") == []


def test_listing_skips_folders_with_invalid_names(tmp_path: Path) -> None:
    home = DataHome.resolve(tmp_path)
    stray = home.parquet_dir / "binance" / "BTC.USDT" / "aggtrades" / "2025-01.parquet"
    stray.parent.mkdir(parents=True)
    stray.write_bytes(b"ignored")
    assert home.list_parquet() == []


def test_raw_path_follows_the_layout(tmp_path: Path) -> None:
    home = DataHome.resolve(tmp_path / "home")
    assert home.raw_path("prov", "SYM", "trades", "SYM-trades-2024-01.zip") == (
        home.raw_dir / "prov" / "SYM" / "trades" / "SYM-trades-2024-01.zip"
    )
    for bad in ("../x.zip", "a/b.zip", ".hidden", "", "a\b.zip", "x" * 129):
        with pytest.raises(DataError, match="file name"):
            home.raw_path("prov", "SYM", "trades", bad)
    with pytest.raises(DataError, match="provider"):
        home.raw_path("../p", "SYM", "trades", "x.zip")
