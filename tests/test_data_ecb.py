"""Tests for the ECB SDMX provider, the fixture command and the CLI. Offline: HTTP is faked.

Every SDMX message here is a hand-built test input (see ecb_fixtures.py).
"""

from __future__ import annotations

import hashlib
import json
import stat
from pathlib import Path

import polars as pl
import pytest
from typer.testing import CliRunner

from ecb_fixtures import TEST_OBS, TEST_SERIES, make_sdmx
from provider_fixtures import FakeClock, FakeTransport, ok
from systokardia.cli import app as cli
from systokardia.cli.app import app
from systokardia.core.errors import DataError
from systokardia.data import DataHome, ecb
from systokardia.data.ecb import (
    ATTRIBUTION,
    ECB_SCHEMA,
    PROVIDER_NAME,
    TERMS,
    EcbProvider,
    ReuseRule,
    check_reuse,
    month_url,
    parse_message,
    parse_series_key,
    series_table,
    write_fixture,
)
from systokardia.data.fetch import FetchPolicy, PoliteFetcher
from systokardia.data.provider import TableDataset, store_table_dataset
from systokardia.ledger import Ledger

SERIES = "EXR.D.USD.EUR.SP00.A"
SYMBOL = "D-USD-EUR-SP00-A"
PERIOD = "2024-01"
URL = month_url(parse_series_key(SERIES), PERIOD)
#: A reuse rule for the test attribute in ecb_fixtures. Test input, not an ECB rule.
TEST_RULES = (ReuseRule(attribute="TEST_REUSE", allowed=frozenset({"open"}), reason="test"),)
runner = CliRunner()


def fetcher(transport: FakeTransport) -> PoliteFetcher:
    clock = FakeClock()
    return PoliteFetcher(
        transport, FetchPolicy(min_interval=0.0), sleep=clock.sleep, clock=clock.time
    )


@pytest.fixture
def home(tmp_path: Path) -> DataHome:
    return DataHome.resolve(tmp_path / "home")


# ---------------------------------------------------------------- series keys and URLs


def test_series_key_and_symbol() -> None:
    key = parse_series_key(SERIES)
    assert (key.flow, key.key, key.symbol) == ("EXR", "D.USD.EUR.SP00.A", SYMBOL)
    assert parse_series_key(SYMBOL) == key
    assert parse_series_key("exr.d.usd.eur.sp00.a") == key


@pytest.mark.parametrize(
    "text",
    [
        "EXR.D..EUR.SP00.A",
        "EXR.D.USD+JPY.EUR.SP00.A",
        "EXR.M.USD.EUR.SP00.A",
        "ICP.D.USD.EUR.SP00.A",
        "EXR.D.USD.EUR.SP00",
        "EXR.D.USD/../EUR.SP00.A",
        "",
    ],
)
def test_only_single_daily_exr_series_are_accepted(text: str) -> None:
    with pytest.raises(DataError):
        parse_series_key(text)


def test_month_url_follows_the_documented_pattern() -> None:
    assert URL == (
        "https://data-api.ecb.europa.eu/service/data/EXR/D.USD.EUR.SP00.A"
        "?startPeriod=2024-01-01&endPeriod=2024-01-31"
        "&format=structurespecificdata&detail=full"
    )
    leap = month_url(parse_series_key(SERIES), "2024-02")
    assert "endPeriod=2024-02-29" in leap
    with pytest.raises(DataError):
        month_url(parse_series_key(SERIES), "2024-13")


# ---------------------------------------------------------------- parsing


def test_parse_keeps_attributes_and_values_verbatim() -> None:
    parsed = parse_message(make_sdmx(), PERIOD)
    assert parsed.series_attributes == TEST_SERIES
    assert [o["TIME_PERIOD"] for o in parsed.observations] == [d for d, _, _ in TEST_OBS]
    table = series_table(parsed)
    assert table.columns == ECB_SCHEMA.names
    assert table["obs_value"].to_list() == ["1.2345", "1.2350", "NaN", None]
    assert table["value"].to_list() == [1.2345, 1.235, None, None]
    assert json.loads(table["obs_attributes"][0]) == {"OBS_STATUS": "A"}
    assert table["time_period"].to_list() == [
        "2024-01-02",
        "2024-01-03",
        "2024-01-04",
        "2024-01-05",
    ]


def test_parse_ignores_the_series_namespace() -> None:
    data = make_sdmx(series_ns="urn:test:structure")
    assert parse_message(data, PERIOD).series_attributes == TEST_SERIES


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (make_sdmx(prolog='<?xml version="1.0"?><!DOCTYPE x [<!ENTITY a "b">]>'), "DOCTYPE"),
        (b"<not-closed", "not valid XML"),
        (b"<other/>", "StructureSpecificData"),
        (make_sdmx(series_count=0), "exactly one series"),
        (make_sdmx(series_count=2), "exactly one series"),
        (make_sdmx(obs=[("2024-1-02", "1.0", {})]), "yyyy-mm-dd"),
        (make_sdmx(obs=[("2024-02-01", "1.0", {})]), "outside"),
        (make_sdmx(obs=[("2024-01-02", "1.0", {}), ("2024-01-02", "1.1", {})]), "twice"),
        (make_sdmx(obs=[]), "no observations"),
    ],
)
def test_bad_messages_are_refused(data: bytes, message: str) -> None:
    with pytest.raises(DataError, match=message):
        parse_message(data, PERIOD)


def test_observation_without_time_period_is_refused() -> None:
    data = make_sdmx().replace(b'TIME_PERIOD="2024-01-03" ', b"")
    with pytest.raises(DataError, match="TIME_PERIOD"):
        parse_message(data, PERIOD)


# ---------------------------------------------------------------- reuse check


def test_reuse_check_without_rules_refuses_everything() -> None:
    with pytest.raises(DataError, match="not configured"):
        check_reuse(SERIES, TEST_SERIES, ())


def test_default_rules_accept_only_the_ecb_as_source_agency() -> None:
    assert [r.attribute for r in ecb.REUSE_RULES] == ["SOURCE_AGENCY"]
    own = {**TEST_SERIES, "SOURCE_AGENCY": "4F0"}
    assert check_reuse(SERIES, own, ecb.REUSE_RULES)["outcome"] == "passed"
    other = {**TEST_SERIES, "SOURCE_AGENCY": "TEST-OTHER"}
    with pytest.raises(DataError, match="SOURCE_AGENCY is 'TEST-OTHER'"):
        check_reuse(SERIES, other, ecb.REUSE_RULES)
    with pytest.raises(DataError, match="SOURCE_AGENCY is None"):
        check_reuse(SERIES, TEST_SERIES, ecb.REUSE_RULES)


def test_reuse_check_passes_and_reports_the_rules() -> None:
    outcome = check_reuse(SERIES, TEST_SERIES, TEST_RULES)
    assert outcome["outcome"] == "passed"
    assert outcome["rules"] == [{"attribute": "TEST_REUSE", "allowed": ["open"], "reason": "test"}]


@pytest.mark.parametrize("value", ["closed", None])
def test_reuse_check_refuses_other_values(value: str | None) -> None:
    attributes = {k: v for k, v in TEST_SERIES.items() if k != "TEST_REUSE"}
    if value is not None:
        attributes["TEST_REUSE"] = value
    with pytest.raises(DataError, match="TEST_REUSE"):
        check_reuse(SERIES, attributes, TEST_RULES)


# ---------------------------------------------------------------- provider


def test_terms_record_what_is_known_and_nothing_more() -> None:
    assert TERMS.publishable == "series_with_attribution"
    assert TERMS.date is None
    assert TERMS.document_sha256 is None
    assert ATTRIBUTION == "Source: ECB statistics"


def test_open_fetches_once_and_caches_read_only(home: DataHome) -> None:
    data = make_sdmx()
    transport = FakeTransport()
    transport.add(URL, ok(data))
    provider = EcbProvider(home, fetcher(transport), reuse_rules=TEST_RULES)
    month = provider.open(SERIES, PERIOD)
    assert isinstance(month, TableDataset)
    raw = home.raw_path(PROVIDER_NAME, SYMBOL, "exr", f"EXR-{SYMBOL}-{PERIOD}.xml")
    assert raw.read_bytes() == data
    assert not raw.stat().st_mode & stat.S_IWRITE
    meta = month.meta
    assert (meta.provider, meta.dataset, meta.symbol, meta.period) == ("ecb", "exr", SYMBOL, PERIOD)
    (source,) = meta.sources
    assert (source.url, source.sha256) == (URL, hashlib.sha256(data).hexdigest())
    assert meta.details["series_key"] == SERIES
    assert meta.details["series_attributes"] == TEST_SERIES
    assert meta.details["attribution"] == ATTRIBUTION
    assert meta.details["reuse_check"]["outcome"] == "passed"
    assert meta.details["values_not_numbers"] == 2
    assert month.table().height == 4
    again = EcbProvider(home, fetcher(transport), reuse_rules=TEST_RULES).open(SYMBOL, PERIOD)
    assert transport.urls == [URL]
    assert again.meta == meta


def test_a_refused_series_is_not_cached(home: DataHome) -> None:
    transport = FakeTransport()
    transport.add(URL, ok(make_sdmx()))
    with pytest.raises(DataError, match="SOURCE_AGENCY"):
        EcbProvider(home, fetcher(transport)).open(SERIES, PERIOD)
    assert not home.raw_dir.exists() or not any(home.raw_dir.rglob("*.xml"))


def test_a_cached_series_is_checked_again(home: DataHome) -> None:
    transport = FakeTransport()
    transport.add(URL, ok(make_sdmx()))
    EcbProvider(home, fetcher(transport), reuse_rules=TEST_RULES).open(SERIES, PERIOD)
    strict = (ReuseRule(attribute="TEST_REUSE", allowed=frozenset({"other"}), reason="test"),)
    with pytest.raises(DataError, match="TEST_REUSE"):
        EcbProvider(home, fetcher(transport), reuse_rules=strict).open(SERIES, PERIOD)


def test_store_table_dataset_records_provenance(home: DataHome) -> None:
    transport = FakeTransport()
    transport.add(URL, ok(make_sdmx()))
    month = EcbProvider(home, fetcher(transport), reuse_rules=TEST_RULES).open(SERIES, PERIOD)
    home.ensure()
    with Ledger(home.ledger_path) as ledger:
        record = store_table_dataset(home, ledger, month)
    assert record.row_count == 4
    assert record.provenance["details"]["series_attributes"] == TEST_SERIES
    assert record.provenance["terms"]["publishable"] == "series_with_attribution"
    stored = pl.read_parquet(home.parquet_path("ecb", SYMBOL, "exr", PERIOD))
    assert stored["obs_value"].to_list() == ["1.2345", "1.2350", "NaN", None]


# ---------------------------------------------------------------- fixture slices


def test_write_fixture_copies_verbatim_with_checksum_and_notice(
    home: DataHome, tmp_path: Path
) -> None:
    data = make_sdmx()
    transport = FakeTransport()
    transport.add(URL, ok(data))
    EcbProvider(home, fetcher(transport), reuse_rules=TEST_RULES).open(SERIES, PERIOD)
    out = tmp_path / "fixtures"
    written = write_fixture(home, SERIES, PERIOD, out)
    name = f"EXR-{SYMBOL}-{PERIOD}.xml"
    assert written == [out / name, out / f"{name}.sha256", out / f"{name}.NOTICE.txt"]
    assert (out / name).read_bytes() == data
    assert (out / f"{name}.sha256").read_text() == f"{hashlib.sha256(data).hexdigest()}  {name}\n"
    notice = (out / f"{name}.NOTICE.txt").read_text()
    assert ATTRIBUTION in notice
    assert URL in notice
    assert "unmodified" in notice
    with pytest.raises(DataError, match="exists"):
        write_fixture(home, SERIES, PERIOD, out)


def test_write_fixture_needs_a_fetched_month(home: DataHome, tmp_path: Path) -> None:
    with pytest.raises(DataError, match="fetch it first"):
        write_fixture(home, SERIES, PERIOD, tmp_path / "fixtures")


# ---------------------------------------------------------------- CLI


@pytest.fixture
def cli_transport(monkeypatch: pytest.MonkeyPatch) -> FakeTransport:
    fake = FakeTransport()
    monkeypatch.setattr(cli, "_fetcher", lambda: fetcher(fake))
    monkeypatch.setattr(ecb, "REUSE_RULES", TEST_RULES)
    return fake


FETCH = ["data", "fetch", "--provider", "ecb", "--series", SERIES, "--month", PERIOD]


def test_cli_fetches_an_ecb_month(cli_transport: FakeTransport, cli_env: Path) -> None:
    cli_transport.add(URL, ok(make_sdmx()))
    result = runner.invoke(app, FETCH)
    assert result.exit_code == 0, result.output
    assert ATTRIBUTION in result.output
    assert "reuse check" in result.output
    again = runner.invoke(app, FETCH)
    assert "already cached" in again.output
    as_json = runner.invoke(app, [*FETCH, "--json"])
    assert json.loads(as_json.output)["status"] == "cached"


def test_cli_fetch_needs_the_right_identifier(cli_transport: FakeTransport, cli_env: Path) -> None:
    no_series = runner.invoke(app, ["data", "fetch", "--provider", "ecb", "--month", PERIOD])
    assert no_series.exit_code == 1
    assert "--series" in no_series.output
    both = runner.invoke(app, [*FETCH, "--symbol", "BTCUSDT"])
    assert both.exit_code == 1
    assert "--symbol" in both.output
    binance = runner.invoke(
        app,
        ["data", "fetch", "--provider", "binance-vision", "--series", SERIES, "--month", PERIOD],
    )
    assert binance.exit_code == 1
    assert "--symbol" in binance.output


def test_cli_fixture_command(cli_transport: FakeTransport, cli_env: Path) -> None:
    cli_transport.add(URL, ok(make_sdmx()))
    assert runner.invoke(app, FETCH).exit_code == 0
    out = cli_env / "fixtures"
    result = runner.invoke(
        app, ["data", "fixture", "--series", SERIES, "--month", PERIOD, "--out", str(out)]
    )
    assert result.exit_code == 0, result.output
    assert (out / f"EXR-{SYMBOL}-{PERIOD}.xml.NOTICE.txt").is_file()
    assert "verbatim" in result.output
