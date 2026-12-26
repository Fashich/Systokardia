"""Shared test helpers."""

from __future__ import annotations

import json
import os
import sqlite3
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit
from urllib.request import url2pathname

import polars as pl
import pytest

from systokardia.data import HOME_ENV, ColumnSpec, TableSchema, default_home
from systokardia.ledger import RegistrationInput

#: Synthetic registration file. Every value in it is a test value, not a research choice.
REGISTRATION_SAMPLE = Path(__file__).parent / "fixtures" / "registration_sample.json"

RegistrationData = dict[str, Any]
MakeRegistration = Callable[..., RegistrationInput]


def sample_registration_data() -> RegistrationData:
    """Return a fresh copy of the synthetic registration as plain JSON data."""
    data: RegistrationData = json.loads(REGISTRATION_SAMPLE.read_text(encoding="utf-8"))
    return data


LEDGER_ENV = "SYSTOKARDIA_LEDGER"


def _real_places() -> tuple[Path, ...]:
    """The owner's data homes and ledger files, read before any test changes the environment."""
    named = [Path(os.environ[name]) for name in (HOME_ENV, LEDGER_ENV) if os.environ.get(name)]
    return tuple(place.expanduser().resolve() for place in (default_home(), *named))


@pytest.fixture(scope="session", autouse=True)
def _no_real_ledger(tmp_path_factory: pytest.TempPathFactory) -> Iterator[None]:
    """Keep every test, known-answer checks included, away from the real ledger.

    The ledger is append-only, so a record a test writes there could never be removed. The
    default data home points to a temporary folder for the whole session, and opening any SQLite
    file in a real data home fails the test, however its path was built.
    """
    real = _real_places()
    connect = sqlite3.connect

    def guarded(database: Any, *args: Any, **kwargs: Any) -> sqlite3.Connection:
        text = os.fsdecode(database)
        path = Path(url2pathname(urlsplit(text).path) if text.startswith("file:") else text)
        resolved = path.resolve()
        if any(resolved.is_relative_to(place) for place in real):
            raise AssertionError(f"a test tried to open the real ledger or data home: {resolved}")
        opened: sqlite3.Connection = connect(database, *args, **kwargs)
        return opened

    with pytest.MonkeyPatch.context() as patch:
        patch.setenv(HOME_ENV, str(tmp_path_factory.mktemp("default-home")))
        patch.delenv(LEDGER_ENV, raising=False)
        patch.setattr(sqlite3, "connect", guarded)
        yield


@pytest.fixture
def registration_data() -> RegistrationData:
    return sample_registration_data()


@pytest.fixture
def make_registration() -> MakeRegistration:
    """Build a validated registration from the sample with top-level fields replaced."""

    def build(**overrides: Any) -> RegistrationInput:
        data = sample_registration_data()
        data.update(overrides)
        return RegistrationInput.model_validate_json(json.dumps(data))

    return build


#: Schema for hand-built test tables. The names and values are test inputs, not market data.
TEST_SCHEMA = TableSchema(
    name="test-trades",
    columns=(
        ColumnSpec(name="time_us", kind="timestamp_us"),
        ColumnSpec(name="trade_id", kind="int64"),
        ColumnSpec(name="price", kind="float64"),
        ColumnSpec(name="qty", kind="float64"),
        ColumnSpec(name="buyer_maker", kind="bool", nullable=True),
        ColumnSpec(name="tag", kind="string", nullable=True),
    ),
    sort_key=("time_us", "trade_id"),
    id_column="trade_id",
    time_column="time_us",
)


def sample_table() -> pl.DataFrame:
    """Return a tiny hand-built table for TEST_SCHEMA. Every value is a test input."""
    return pl.DataFrame(
        {
            "time_us": [1_000_000, 2_000_000, 3_000_000],
            "trade_id": [1, 2, 3],
            "price": [10.5, 11.0, 10.75],
            "qty": [0.25, 1.0, 2.5],
            "buyer_maker": [True, None, False],
            "tag": ["a", None, "c"],
        },
        schema={
            "time_us": pl.Int64,
            "trade_id": pl.Int64,
            "price": pl.Float64,
            "qty": pl.Float64,
            "buyer_maker": pl.Boolean,
            "tag": pl.String,
        },
    )


@pytest.fixture
def cli_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point the CLI's default data home into ``tmp_path`` and run from there.

    No test may read or write the real per-user data home or a ledger in the repository.
    """
    monkeypatch.setenv("SYSTOKARDIA_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("SYSTOKARDIA_LEDGER", raising=False)
    monkeypatch.chdir(tmp_path)
    return tmp_path
