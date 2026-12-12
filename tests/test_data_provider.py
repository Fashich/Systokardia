"""The provider interface, storing provider datasets, and the network import boundary."""

from __future__ import annotations

import ast
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

import polars as pl
import pytest

from systokardia.core.errors import DataError
from systokardia.data import DataHome
from systokardia.data.provider import (
    TRADE_SCHEMA,
    DatasetMeta,
    MarketDataProvider,
    ProviderDataset,
    ProviderTerms,
    SourceFile,
    Trade,
    store_provider_dataset,
    trades_from_batches,
)
from systokardia.ledger import Ledger

SRC = Path(__file__).resolve().parents[1] / "src" / "systokardia"
NOW = datetime(2026, 12, 8, 9, 0, tzinfo=UTC)

#: Terms of an invented provider used only to show the interface. Not a real document.
TEST_TERMS = ProviderTerms(
    title="Test provider terms (test input)",
    version="0.1",
    date="2026-01-01",
    document_sha256="a" * 64,
    date_read="2026-12-08",
    license="test-only",
    redistribution="never",
    publishable="none",
)


class MemoryDataset:
    """A dataset that lives in memory. Every value in it is a test input."""

    def __init__(self, batches: list[pl.DataFrame]) -> None:
        self._batches = batches
        self.meta = DatasetMeta(
            provider="memory",
            dataset="aggtrades",
            symbol="TESTUSDT",
            period="2024-01",
            terms=TEST_TERMS,
            accessed_at="2026-12-08T08:15:30Z",
            sources=(SourceFile(name="memory.csv", url="memory://test", sha256="b" * 64),),
            details={"note": "test input"},
        )

    def batches(self) -> Iterator[pl.DataFrame]:
        return iter(self._batches)

    def trades(self) -> Iterator[Trade]:
        return trades_from_batches(self.batches())


class MemoryProvider:
    """A second provider written outside the core, as another source would be."""

    name = "memory"
    dataset = "aggtrades"
    terms = TEST_TERMS

    def __init__(self, batches: list[pl.DataFrame]) -> None:
        self._batches = batches

    def open(self, symbol: str, period: str) -> ProviderDataset:
        return MemoryDataset(self._batches)


def batch(ids: list[int]) -> pl.DataFrame:
    """Rows built by hand for this test. Not market data."""
    return pl.DataFrame(
        {
            "agg_id": ids,
            "price": [1.0 + i for i in ids],
            "qty": [0.5] * len(ids),
            "first_id": ids,
            "last_id": ids,
            "time_us": [1_700_000_000_000_000 + i for i in ids],
            "is_buyer_maker": [i % 2 == 0 for i in ids],
            "is_best_match": [True] * len(ids),
        },
        schema={spec.name: pl.Int64 for spec in TRADE_SCHEMA.columns}
        | {"price": pl.Float64, "qty": pl.Float64}
        | {"is_buyer_maker": pl.Boolean, "is_best_match": pl.Boolean},
    )


def test_trade_schema_is_keyed_by_the_aggregate_id() -> None:
    assert TRADE_SCHEMA.names == [
        "agg_id",
        "price",
        "qty",
        "first_id",
        "last_id",
        "time_us",
        "is_buyer_maker",
        "is_best_match",
    ]
    assert (TRADE_SCHEMA.sort_key, TRADE_SCHEMA.id_column, TRADE_SCHEMA.time_column) == (
        ("agg_id",),
        "agg_id",
        "time_us",
    )
    assert list(Trade._fields) == TRADE_SCHEMA.names


def test_a_second_provider_implements_the_interface() -> None:
    provider = MemoryProvider([batch([1, 2])])
    assert isinstance(provider, MarketDataProvider)
    dataset = provider.open("TESTUSDT", "2024-01")
    assert isinstance(dataset, ProviderDataset)
    assert [trade.agg_id for trade in dataset.trades()] == [1, 2]


def test_trades_are_produced_lazily() -> None:
    def endless() -> Iterator[pl.DataFrame]:
        start = 0
        while True:
            yield batch([start, start + 1])
            start += 2

    trades = trades_from_batches(endless())
    assert [next(trades).agg_id for _ in range(5)] == [0, 1, 2, 3, 4]


def test_store_records_provenance_in_the_ledger(tmp_path: Path) -> None:
    home = DataHome.resolve(tmp_path / "home")
    dataset = MemoryProvider([batch([1, 2]), batch([3])]).open("TESTUSDT", "2024-01")
    with Ledger(tmp_path / "ledger.sqlite") as ledger:
        record = store_provider_dataset(home, ledger, dataset, now=NOW)
        assert ledger.verify_chain() == []
    assert (record.provider, record.symbol, record.dataset, record.period) == (
        "memory",
        "TESTUSDT",
        "aggtrades",
        "2024-01",
    )
    assert record.row_count == 3
    assert record.source_hashes == {"memory.csv": "b" * 64}
    assert record.provenance["terms"]["version"] == "0.1"
    assert record.provenance["accessed_at"] == "2026-12-08T08:15:30Z"
    assert record.provenance["access_date"] == "2026-12-08"
    assert record.provenance["details"] == {"note": "test input"}
    assert record.provenance["sources"][0]["url"] == "memory://test"
    assert home.parquet_path("memory", "TESTUSDT", "aggtrades", "2024-01").is_file()


def test_store_refuses_an_empty_dataset(tmp_path: Path) -> None:
    home = DataHome.resolve(tmp_path / "home")
    dataset = MemoryProvider([]).open("TESTUSDT", "2024-01")
    with Ledger(tmp_path / "ledger.sqlite") as ledger, pytest.raises(DataError, match="no trades"):
        store_provider_dataset(home, ledger, dataset, now=NOW)


def test_meta_checks_names_and_dates() -> None:
    with pytest.raises(ValueError, match="accessed_at"):
        DatasetMeta(
            provider="memory",
            dataset="aggtrades",
            symbol="TESTUSDT",
            period="2024-01",
            terms=TEST_TERMS,
            accessed_at="2026-12-08",
            sources=(),
        )
    with pytest.raises(ValueError, match="sha256"):
        SourceFile(name="x", url="memory://x", sha256="nope")


# The network boundary (ADR 0004): only the fetch module may talk to the network.

NETWORK_MODULES = {
    "urllib.request",
    "urllib3",
    "http.client",
    "socket",
    "ssl",
    "requests",
    "httpx",
    "aiohttp",
}


def _imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module)
            found.update(f"{node.module}.{alias.name}" for alias in node.names)
    return found


def _modules() -> dict[str, set[str]]:
    return {path.relative_to(SRC).as_posix(): _imports(path) for path in sorted(SRC.rglob("*.py"))}


def test_only_the_fetch_module_imports_a_network_client() -> None:
    users = {
        name
        for name, imports in _modules().items()
        if any(i == m or i.startswith(f"{m}.") for i in imports for m in NETWORK_MODULES)
    }
    assert users == {"data/fetch.py"}


def test_only_the_cli_builds_a_fetcher() -> None:
    users = {
        name
        for name, imports in _modules().items()
        if any(i.startswith("systokardia.data.fetch") for i in imports)
    }
    assert users == {"cli/app.py"}


def test_core_ledger_and_data_package_never_import_the_provider_modules() -> None:
    for name, imports in _modules().items():
        if name.startswith(("core/", "ledger/")) or name == "data/__init__.py":
            assert not any(
                i.startswith(("systokardia.data.fetch", "systokardia.data.binance_vision"))
                for i in imports
            ), name


def test_fetch_time_is_provenance_not_identity(tmp_path: Path) -> None:
    home = DataHome.resolve(tmp_path / "home")
    first = MemoryProvider([batch([1, 2])]).open("TESTUSDT", "2024-01")
    later = MemoryDataset([batch([1, 2])])
    later.meta = first.meta.model_copy(update={"accessed_at": "2026-12-09T10:00:00Z"})
    with Ledger(tmp_path / "ledger.sqlite") as ledger:
        a = store_provider_dataset(home, ledger, first, now=NOW)
        home.parquet_path("memory", "TESTUSDT", "aggtrades", "2024-01").chmod(0o600)
        home.parquet_path("memory", "TESTUSDT", "aggtrades", "2024-01").unlink()
        b = store_provider_dataset(home, ledger, later, now=NOW)
    assert a.content_hash == b.content_hash
    assert (a.provenance["accessed_at"], b.provenance["accessed_at"]) == (
        "2026-12-08T08:15:30Z",
        "2026-12-09T10:00:00Z",
    )
