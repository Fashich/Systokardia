"""Binance Vision monthly spot aggTrades provider. Offline: zips are hand-built test inputs."""

from __future__ import annotations

import hashlib
import os
import stat
from datetime import UTC, datetime
from pathlib import Path

import polars as pl
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from provider_fixtures import (
    TEST_ROWS_MS,
    FakeClock,
    FakeTransport,
    checksum_text,
    make_csv,
    make_zip,
    ok,
    write_file,
)
from systokardia.core.errors import DataError
from systokardia.data import DataHome, content_hash, normalize, timestamps_to_us
from systokardia.data.binance_vision import (
    BASE_URL,
    DATASET,
    PROVIDER_NAME,
    TERMS,
    AggTradesZip,
    BinanceVisionProvider,
    detect_time_unit,
    monthly_aggtrades_url,
)
from systokardia.data.fetch import FetchPolicy, PoliteFetcher
from systokardia.data.provider import TRADE_SCHEMA, MarketDataProvider, Trade

SYMBOL, PERIOD = "TESTUSDT", "2024-01"
ZIP_NAME = f"{SYMBOL}-aggTrades-{PERIOD}.zip"
ZIP_URL = f"{BASE_URL}data/spot/monthly/aggTrades/{SYMBOL}/{ZIP_NAME}"
MS_MIN, MS_MAX = 10**11, 10**14 - 1
US_MIN, US_MAX = 10**14, 10**17 - 1


def zip_file(tmp_path: Path, csv_text: str, name: str = "t.zip") -> Path:
    return write_file(tmp_path / name, make_zip(csv_text))


def frame_of(path: Path, batch_bytes: int = 1 << 20) -> pl.DataFrame:
    return pl.concat(list(AggTradesZip(path, batch_bytes=batch_bytes).batches()))


# Names and URLs


def test_monthly_url_follows_the_documented_layout() -> None:
    assert monthly_aggtrades_url("BTCUSDT", "2024-01") == (
        "BTCUSDT-aggTrades-2024-01.zip",
        "https://data.binance.vision/data/spot/monthly/aggTrades/BTCUSDT/"
        "BTCUSDT-aggTrades-2024-01.zip",
    )


@pytest.mark.parametrize(("symbol", "period"), [("btc/usdt", "2024-01"), ("BTCUSDT", "2024-13")])
def test_monthly_url_refuses_bad_names(symbol: str, period: str) -> None:
    with pytest.raises(DataError):
        monthly_aggtrades_url(symbol, period)


def test_symbols_are_upper_cased() -> None:
    assert monthly_aggtrades_url("btcusdt", "2024-01")[0] == "BTCUSDT-aggTrades-2024-01.zip"


def test_terms_match_the_recorded_document() -> None:
    assert (TERMS.version, TERMS.date, TERMS.license, TERMS.redistribution) == (
        "1.0",
        "2026-08-26",
        "CC BY-NC-SA 4.0",
        "never",
    )
    assert TERMS.document_sha256 == (
        "0ec62cd26207f8be17f424d83240f671280ec4b17f7ef9a0026e7b6e0258121f"
    )


# Timestamp unit detection


def test_detects_milliseconds_and_microseconds() -> None:
    assert detect_time_unit(pl.Series([1_700_000_000_000, 1_700_000_000_001])) == "ms"
    assert detect_time_unit(pl.Series([1_735_689_600_010_866])) == "us"


@pytest.mark.parametrize(
    ("values", "message"),
    [
        ([1_700_000_000_000, 1_735_689_600_010_866], "mixed"),
        ([1_700_000_000], "cannot tell"),
        ([10**18], "cannot tell"),
        ([-5], "cannot tell"),
        ([], "no timestamps"),
    ],
)
def test_detection_refuses_what_it_cannot_tell(values: list[int], message: str) -> None:
    with pytest.raises(DataError, match=message):
        detect_time_unit(pl.Series(values, dtype=pl.Int64))


def test_detection_ignores_nulls_but_needs_one_value() -> None:
    assert detect_time_unit(pl.Series([None, 1_700_000_000_000], dtype=pl.Int64)) == "ms"
    with pytest.raises(DataError, match="no timestamps"):
        detect_time_unit(pl.Series([None], dtype=pl.Int64))


@given(st.lists(st.integers(MS_MIN, MS_MAX), min_size=1, max_size=50))
def test_detection_is_idempotent_for_milliseconds(values: list[int]) -> None:
    series = pl.Series(values, dtype=pl.Int64)
    once = timestamps_to_us(series, detect_time_unit(series))
    twice = timestamps_to_us(once, detect_time_unit(once))
    assert detect_time_unit(series) == "ms"
    assert detect_time_unit(once) == "us"
    assert twice.to_list() == once.to_list() == [v * 1000 for v in values]


@given(st.lists(st.integers(US_MIN, US_MAX), min_size=1, max_size=50))
def test_detection_is_idempotent_for_microseconds(values: list[int]) -> None:
    assert detect_time_unit(pl.Series(values, dtype=pl.Int64)) == "us"


# Reading zip files

#: Property tests below write a zip per example, so they get fewer examples and no deadline.
FILE_PROPERTY = settings(
    max_examples=30, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)


def test_millisecond_file_is_normalized_to_microseconds(tmp_path: Path) -> None:
    source = AggTradesZip(zip_file(tmp_path, make_csv(unit="ms")))
    assert (source.time_unit, source.header, source.member) == (
        "ms",
        None,
        "TESTUSDT-aggTrades-2024-01.csv",
    )
    frame = pl.concat(list(source.batches()))
    assert frame.columns == TRADE_SCHEMA.names
    assert frame["time_us"].to_list() == [row[5] * 1000 for row in TEST_ROWS_MS]
    assert frame["is_buyer_maker"].to_list() == [True, False, True, False]
    assert frame["is_best_match"].to_list() == [True, True, False, True]
    assert frame["price"].to_list() == [10.5, 10.75, 10.25, 10.5]


def test_microsecond_file_keeps_its_values(tmp_path: Path) -> None:
    source = AggTradesZip(zip_file(tmp_path, make_csv(unit="us")))
    assert source.time_unit == "us"
    frame = pl.concat(list(source.batches()))
    assert frame["time_us"].to_list() == [row[5] * 1000 for row in TEST_ROWS_MS]


@pytest.mark.parametrize("unit", ["ms", "us"])
def test_files_with_and_without_a_header_give_the_same_table(tmp_path: Path, unit: str) -> None:
    with_header = AggTradesZip(zip_file(tmp_path, make_csv(unit=unit, header=True), "h.zip"))
    without = AggTradesZip(zip_file(tmp_path, make_csv(unit=unit), "n.zip"))
    assert with_header.header is not None
    assert with_header.header[0] == "agg_trade_id"
    assert without.header is None
    assert pl.concat(list(with_header.batches())).equals(pl.concat(list(without.batches())))


def test_unit_and_layout_do_not_change_the_content_hash(tmp_path: Path) -> None:
    hashes = {
        content_hash(
            frame_of(zip_file(tmp_path, make_csv(unit=u, header=h), f"{u}{h}.zip")), TRADE_SCHEMA
        )
        for u in ("ms", "us")
        for h in (True, False)
    }
    assert len(hashes) == 1


def test_small_batches_give_the_same_table(tmp_path: Path) -> None:
    path = zip_file(tmp_path, make_csv(header=True))
    batches = list(AggTradesZip(path, batch_bytes=40).batches())
    assert len(batches) > 1
    assert pl.concat(batches).equals(frame_of(path))


def test_trades_are_a_lazy_iterator_of_trade_tuples(tmp_path: Path) -> None:
    trades = AggTradesZip(zip_file(tmp_path, make_csv())).trades()
    first = next(trades)
    assert first == Trade(101, 10.5, 0.25, 1001, 1002, 1_700_000_000_000_000, True, True)
    assert len(list(trades)) == 3


def test_a_file_that_changes_unit_midway_is_refused(tmp_path: Path) -> None:
    rows = [*TEST_ROWS_MS[:2], (*TEST_ROWS_MS[2][:5], 1_700_000_001_000_000, "True", "True")]
    path = zip_file(tmp_path, make_csv(rows=rows))
    with pytest.raises(DataError, match="mixed"):
        AggTradesZip(path)
    many = [*TEST_ROWS_MS] * 5 + [(*TEST_ROWS_MS[0][:5], 1_700_000_001_000_000, "True", "True")]
    late = AggTradesZip(zip_file(tmp_path, make_csv(rows=many), "late.zip"), batch_bytes=60)
    with pytest.raises(DataError, match="changes timestamp unit"):
        list(late.batches())


@pytest.mark.parametrize(
    ("csv_text", "message"),
    [
        ("", "no trades"),
        (make_csv(header=True).splitlines()[0] + "\n", "no trades"),
        ("1,2,3\n", "8 columns"),
        ("agg,price\n1,2\n", "8 columns"),
        ("101,10.5,0.25,1001,1002,1700000000000,maybe,True\n", "is_buyer_maker"),
        ("101,abc,0.25,1001,1002,1700000000000,True,True\n", "cannot parse"),
        ("101,10.5,,1001,1002,1700000000000,True,True\n", "null"),
    ],
)
def test_bad_files_are_refused(tmp_path: Path, csv_text: str, message: str) -> None:
    path = zip_file(tmp_path, csv_text)
    with pytest.raises(DataError, match=message):
        list(AggTradesZip(path).batches())


def test_archives_need_exactly_one_csv(tmp_path: Path) -> None:
    import zipfile

    empty = tmp_path / "empty.zip"
    with zipfile.ZipFile(empty, "w"):
        pass
    with pytest.raises(DataError, match="exactly one CSV"):
        AggTradesZip(empty)
    two = tmp_path / "two.zip"
    with zipfile.ZipFile(two, "w") as archive:
        archive.writestr("a.csv", make_csv())
        archive.writestr("b.csv", make_csv())
    with pytest.raises(DataError, match="exactly one CSV"):
        AggTradesZip(two)
    broken = write_file(tmp_path / "broken.zip", b"not a zip")
    with pytest.raises(DataError, match="not a readable zip"):
        AggTradesZip(broken)


def test_a_bom_before_the_header_is_ignored(tmp_path: Path) -> None:
    bom = chr(0xFEFF)
    source = AggTradesZip(zip_file(tmp_path, bom + make_csv(header=True)))
    assert source.header is not None
    assert source.header[0] == "agg_trade_id"


@FILE_PROPERTY
@given(
    st.lists(st.integers(0, 10**6), min_size=1, max_size=30),
    st.integers(MS_MIN, MS_MAX - 10**9),
    st.sampled_from(["ms", "us"]),
)
def test_sorted_input_gives_monotonic_timestamps(
    tmp_path_factory: pytest.TempPathFactory, steps: list[int], start: int, unit: str
) -> None:
    times = [start + sum(steps[: i + 1]) for i in range(len(steps))]
    rows = [(i, "1.0", "1.0", i, i, t, "True", "True") for i, t in enumerate(times)]
    path = zip_file(tmp_path_factory.mktemp("z"), make_csv(unit=unit, rows=rows))
    frame = frame_of(path)
    assert frame["time_us"].is_sorted()
    assert frame["time_us"].to_list() == [t * 1000 for t in times]
    _, report = normalize(frame, TRADE_SCHEMA)
    assert report.out_of_order == 0


@FILE_PROPERTY
@given(st.integers(1, 200), st.booleans())
def test_content_hash_is_stable_across_batch_sizes(
    tmp_path_factory: pytest.TempPathFactory, batch_bytes: int, header: bool
) -> None:
    path = zip_file(tmp_path_factory.mktemp("z"), make_csv(header=header))
    expected = content_hash(frame_of(path), TRADE_SCHEMA)
    assert content_hash(frame_of(path, batch_bytes), TRADE_SCHEMA) == expected


# The provider: checksum, cache and metadata


def provider_for(
    tmp_path: Path, transport: FakeTransport
) -> tuple[BinanceVisionProvider, DataHome]:
    home = DataHome.resolve(tmp_path / "home")
    clock = FakeClock()
    fetcher = PoliteFetcher(
        transport, FetchPolicy(min_interval=0.0), sleep=clock.sleep, clock=clock.time
    )
    return BinanceVisionProvider(home, fetcher), home


def serve(transport: FakeTransport, data: bytes, checksum: str | None = None) -> None:
    transport.add(ZIP_URL + ".CHECKSUM", ok((checksum or checksum_text(data, ZIP_NAME)).encode()))
    transport.add(ZIP_URL, ok(data, 64))


def test_provider_satisfies_the_interface(tmp_path: Path) -> None:
    provider, _ = provider_for(tmp_path, FakeTransport())
    assert isinstance(provider, MarketDataProvider)
    assert (provider.name, provider.terms) == (PROVIDER_NAME, TERMS)


def test_open_downloads_verifies_and_describes_the_file(tmp_path: Path) -> None:
    data = make_zip(make_csv(unit="us", header=True))
    transport = FakeTransport()
    serve(transport, data)
    provider, home = provider_for(tmp_path, transport)
    dataset = provider.open("testusdt", PERIOD)
    meta = dataset.meta
    digest = hashlib.sha256(data).hexdigest()
    assert (meta.provider, meta.dataset, meta.symbol, meta.period) == (
        PROVIDER_NAME,
        DATASET,
        SYMBOL,
        PERIOD,
    )
    assert meta.access_date == meta.accessed_at[:10] == datetime.now(UTC).date().isoformat()
    assert meta.terms == TERMS
    assert [(s.name, s.url, s.sha256) for s in meta.sources] == [(ZIP_NAME, ZIP_URL, digest)]
    assert meta.details["time_unit"] == "us"
    assert meta.details["header"] is True
    assert meta.source_hashes() == {ZIP_NAME: digest}
    provenance = meta.provenance()
    assert provenance["terms"]["version"] == "1.0"
    assert provenance["access_date"] == meta.access_date
    assert provenance["accessed_at"] == meta.accessed_at
    raw = home.raw_path(PROVIDER_NAME, SYMBOL, DATASET, ZIP_NAME)
    assert raw.read_bytes() == data
    checksum = raw.with_name(ZIP_NAME + ".CHECKSUM")
    assert checksum.is_file()
    assert not checksum.stat().st_mode & stat.S_IWRITE
    assert transport.urls == [ZIP_URL + ".CHECKSUM", ZIP_URL]
    assert pl.concat(list(dataset.batches())).height == len(TEST_ROWS_MS)


def test_a_cached_file_is_not_fetched_again(tmp_path: Path) -> None:
    data = make_zip(make_csv())
    transport = FakeTransport()
    serve(transport, data)
    provider, _ = provider_for(tmp_path, transport)
    provider.open(SYMBOL, PERIOD)
    provider.open(SYMBOL, PERIOD)
    assert transport.urls == [ZIP_URL + ".CHECKSUM", ZIP_URL]


def test_access_time_is_the_fetch_time(tmp_path: Path) -> None:
    transport = FakeTransport()
    serve(transport, make_zip(make_csv()))
    provider, home = provider_for(tmp_path, transport)
    provider.open(SYMBOL, PERIOD)
    raw = home.raw_path(PROVIDER_NAME, SYMBOL, DATASET, ZIP_NAME)
    downloaded = datetime(2026, 12, 8, 23, 30, tzinfo=UTC).timestamp()
    os.utime(raw, (downloaded, downloaded))
    meta = provider.open(SYMBOL, PERIOD).meta
    assert (meta.accessed_at, meta.access_date) == ("2026-12-08T23:30:00Z", "2026-12-08")


def test_a_wrong_checksum_fails_and_caches_no_data(tmp_path: Path) -> None:
    data = make_zip(make_csv())
    transport = FakeTransport()
    serve(transport, data, checksum=f"{'0' * 64}  {ZIP_NAME}\n")
    provider, home = provider_for(tmp_path, transport)
    with pytest.raises(DataError, match="does not match its checksum"):
        provider.open(SYMBOL, PERIOD)
    raw = home.raw_path(PROVIDER_NAME, SYMBOL, DATASET, ZIP_NAME)
    assert not raw.exists()
    assert not raw.with_name(ZIP_NAME + ".CHECKSUM").exists()
    transport.add(ZIP_URL + ".CHECKSUM", ok(checksum_text(data, ZIP_NAME).encode()))
    assert provider.open(SYMBOL, PERIOD).meta.sources[0].sha256 == hashlib.sha256(data).hexdigest()


def test_a_damaged_cached_file_is_reported_not_replaced(tmp_path: Path) -> None:
    data = make_zip(make_csv())
    transport = FakeTransport()
    serve(transport, data)
    provider, home = provider_for(tmp_path, transport)
    raw = home.raw_path(PROVIDER_NAME, SYMBOL, DATASET, ZIP_NAME)
    write_file(raw, b"damaged")
    with pytest.raises(DataError, match="does not match its checksum"):
        provider.open(SYMBOL, PERIOD)
    assert raw.read_bytes() == b"damaged"


def test_a_checksum_file_for_another_name_is_refused(tmp_path: Path) -> None:
    data = make_zip(make_csv())
    transport = FakeTransport()
    serve(transport, data, checksum=checksum_text(data, "OTHER.zip"))
    provider, home = provider_for(tmp_path, transport)
    with pytest.raises(DataError, match="no checksum"):
        provider.open(SYMBOL, PERIOD)
    assert (
        not home.raw_path(PROVIDER_NAME, SYMBOL, DATASET, ZIP_NAME)
        .with_name(ZIP_NAME + ".CHECKSUM")
        .exists()
    )


def test_a_missing_month_is_reported(tmp_path: Path) -> None:
    provider, _ = provider_for(tmp_path, FakeTransport())
    with pytest.raises(DataError, match="not found"):
        provider.open(SYMBOL, PERIOD)
