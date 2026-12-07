"""CLI tests for data fetch, data manifest and data verify-manifest. Offline: HTTP is faked."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from provider_fixtures import FakeClock, FakeTransport, checksum_text, make_csv, make_zip, ok
from systokardia.cli import app as cli
from systokardia.cli.app import app
from systokardia.data import DataHome
from systokardia.data.binance_vision import BASE_URL
from systokardia.data.fetch import FetchPolicy, PoliteFetcher
from systokardia.ledger import Ledger

pytestmark = pytest.mark.usefixtures("cli_env")
runner = CliRunner()

SYMBOL, PERIOD = "TESTUSDT", "2024-01"
ZIP_NAME = f"{SYMBOL}-aggTrades-{PERIOD}.zip"
ZIP_URL = f"{BASE_URL}data/spot/monthly/aggTrades/{SYMBOL}/{ZIP_NAME}"
FETCH = ["data", "fetch", "--provider", "binance-vision", "--symbol", SYMBOL, "--month", PERIOD]


@pytest.fixture
def transport(monkeypatch: pytest.MonkeyPatch) -> FakeTransport:
    fake = FakeTransport()
    clock = FakeClock()

    def fetcher() -> PoliteFetcher:
        return PoliteFetcher(
            fake, FetchPolicy(min_interval=0.0), sleep=clock.sleep, clock=clock.time
        )

    monkeypatch.setattr(cli, "_fetcher", fetcher)
    return fake


def serve(transport: FakeTransport, data: bytes, digest_for: bytes | None = None) -> None:
    transport.add(ZIP_URL + ".CHECKSUM", ok(checksum_text(digest_for or data, ZIP_NAME).encode()))
    transport.add(ZIP_URL, ok(data, 64))


def home(cli_env: Path) -> DataHome:
    return DataHome.resolve(cli_env / "home")


def test_fetch_downloads_stores_and_records(transport: FakeTransport, cli_env: Path) -> None:
    data = make_zip(make_csv(unit="us", header=True))
    serve(transport, data)
    result = runner.invoke(app, FETCH)
    assert result.exit_code == 0, result.output
    assert "time unit   us (detected from the file)" in result.output
    assert "header row  yes" in result.output
    assert "CC BY-NC-SA 4.0" in result.output
    with Ledger(home(cli_env).ledger_path) as ledger:
        (record,) = ledger.list_datasets()
    assert record.source_hashes == {ZIP_NAME: hashlib.sha256(data).hexdigest()}
    assert record.provenance["details"]["time_unit"] == "us"
    assert record.row_count == 4
    assert home(cli_env).parquet_path("binance-vision", SYMBOL, "aggtrades", PERIOD).is_file()


def test_fetch_json(transport: FakeTransport) -> None:
    serve(transport, make_zip(make_csv()))
    result = runner.invoke(app, [*FETCH, "--json"])
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert data["status"] == "fetched"
    assert data["record"]["provenance"]["details"]["time_unit"] == "ms"
    assert data["record"]["provenance"]["terms"]["version"] == "1.0"


def test_fetch_lower_case_symbol_is_upper_cased(transport: FakeTransport) -> None:
    serve(transport, make_zip(make_csv()))
    args = [*FETCH]
    args[args.index(SYMBOL)] = SYMBOL.lower()
    assert runner.invoke(app, args).exit_code == 0


def test_fetch_twice_uses_the_cache(transport: FakeTransport) -> None:
    serve(transport, make_zip(make_csv()))
    assert runner.invoke(app, FETCH).exit_code == 0
    calls = len(transport.calls)
    result = runner.invoke(app, FETCH)
    assert result.exit_code == 0, result.output
    assert "already cached" in result.output
    assert len(transport.calls) == calls
    again = json.loads(runner.invoke(app, [*FETCH, "--json"]).output)
    assert again["status"] == "cached"
    assert again["record"]["dataset_id"].startswith("ds-")


def test_fetch_rebuilds_a_lost_parquet_from_the_raw_cache(
    transport: FakeTransport, cli_env: Path
) -> None:
    serve(transport, make_zip(make_csv()))
    assert runner.invoke(app, FETCH).exit_code == 0
    calls = len(transport.calls)
    target = home(cli_env).parquet_path("binance-vision", SYMBOL, "aggtrades", PERIOD)
    target.chmod(0o600)
    target.unlink()
    result = runner.invoke(app, FETCH)
    assert result.exit_code == 0, result.output
    assert len(transport.calls) == calls
    with Ledger(home(cli_env).ledger_path) as ledger:
        assert len(ledger.list_datasets()) == 1


def test_fetch_with_a_wrong_checksum_fails(transport: FakeTransport, cli_env: Path) -> None:
    serve(transport, make_zip(make_csv()), digest_for=b"something else")
    result = runner.invoke(app, FETCH)
    assert result.exit_code == 1
    assert "does not match its checksum" in result.output
    assert not home(cli_env).ledger_path.exists()


def test_fetch_refuses_an_unknown_provider() -> None:
    args = [*FETCH]
    args[args.index("binance-vision")] = "nowhere"
    result = runner.invoke(app, args)
    assert result.exit_code == 1
    assert "unknown provider" in result.output


def test_fetch_reports_normalization_warnings(transport: FakeTransport) -> None:
    rows = [
        (2, "1.0", "1.0", 2, 2, 1_700_000_000_000, "True", "True"),
        (1, "1.0", "1.0", 1, 1, 1_700_000_000_001, "True", "True"),
    ]
    serve(transport, make_zip(make_csv(rows=rows)))
    result = runner.invoke(app, FETCH)
    assert result.exit_code == 0, result.output
    assert "warning: 1 row is out of order" in result.output


def test_manifest_and_verify_round_trip(transport: FakeTransport, cli_env: Path) -> None:
    serve(transport, make_zip(make_csv()))
    assert runner.invoke(app, FETCH).exit_code == 0
    out = cli_env / "manifest.json"
    made = runner.invoke(
        app,
        [
            "data",
            "manifest",
            "--dataset",
            f"binance-vision/{SYMBOL}/aggtrades",
            "--month",
            PERIOD,
            "--title",
            "test case study",
            "--out",
            str(out),
        ],
    )
    assert made.exit_code == 0, made.output
    assert json.loads(out.read_text(encoding="utf-8"))["files"][0]["name"] == ZIP_NAME
    checked = runner.invoke(app, ["data", "verify-manifest", str(out)])
    assert checked.exit_code == 0, checked.output
    assert "1 of 1 files match" in checked.output
    as_json = json.loads(runner.invoke(app, ["data", "verify-manifest", str(out), "--json"]).output)
    assert as_json[0]["status"] == "ok"


def test_verify_manifest_in_a_folder_reports_problems(
    transport: FakeTransport, cli_env: Path
) -> None:
    serve(transport, make_zip(make_csv()))
    runner.invoke(app, FETCH)
    out = cli_env / "m.json"
    runner.invoke(
        app,
        [
            "data",
            "manifest",
            "--dataset",
            f"binance-vision/{SYMBOL}/aggtrades",
            "--month",
            PERIOD,
            "--title",
            "t",
            "--out",
            str(out),
        ],
    )
    folder = cli_env / "downloads"
    folder.mkdir()
    missing = runner.invoke(app, ["data", "verify-manifest", str(out), "--dir", str(folder)])
    assert missing.exit_code == 1
    assert "missing" in missing.output
    (folder / ZIP_NAME).write_bytes(b"not the same file")
    changed = runner.invoke(app, ["data", "verify-manifest", str(out), "--dir", str(folder)])
    assert changed.exit_code == 1
    assert "mismatch" in changed.output


def test_manifest_needs_recorded_months(cli_env: Path) -> None:
    result = runner.invoke(
        app,
        [
            "data",
            "manifest",
            "--dataset",
            "binance-vision/TESTUSDT/aggtrades",
            "--month",
            PERIOD,
            "--title",
            "t",
            "--out",
            str(cli_env / "m.json"),
        ],
    )
    assert result.exit_code == 1
    assert "no dataset record" in result.output
    bad = runner.invoke(
        app,
        [
            "data",
            "manifest",
            "--dataset",
            "only-two/parts",
            "--month",
            PERIOD,
            "--title",
            "t",
            "--out",
            str(cli_env / "m.json"),
        ],
    )
    assert bad.exit_code == 1
    assert "PROVIDER/SYMBOL/DATASET" in bad.output


def test_default_fetcher_is_polite() -> None:
    fetcher = cli._fetcher()
    assert isinstance(fetcher, PoliteFetcher)


def test_manifest_refuses_a_month_given_twice(transport: FakeTransport, cli_env: Path) -> None:
    serve(transport, make_zip(make_csv()))
    assert runner.invoke(app, FETCH).exit_code == 0
    args = ["data", "manifest", "--dataset", f"binance-vision/{SYMBOL}/aggtrades"]
    args += ["--month", PERIOD, "--month", PERIOD, "--title", "t", "--out", str(cli_env / "m.json")]
    result = runner.invoke(app, args)
    assert result.exit_code == 1
    assert "more than once" in result.output
