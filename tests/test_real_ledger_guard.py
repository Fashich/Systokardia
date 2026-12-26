"""The session guard in ``conftest.py`` keeps tests away from the real ledger."""

from __future__ import annotations

import sqlite3

import pytest

from systokardia.data import DataHome, default_home
from systokardia.ledger import Ledger


def test_the_default_home_is_temporary() -> None:
    assert DataHome.resolve().root != default_home().resolve()


def test_opening_the_real_ledger_fails() -> None:
    # Read-only and without a Ledger, so a broken guard could not write anything either.
    uri = (default_home() / "ledger.sqlite").resolve().as_uri()
    with pytest.raises(AssertionError, match="real ledger"):
        sqlite3.connect(f"{uri}?mode=ro", uri=True)


def test_the_guard_covers_the_ledger_class(monkeypatch: pytest.MonkeyPatch) -> None:
    opened: list[str] = []

    def refuse(database: str, **_: object) -> None:
        opened.append(database)
        raise AssertionError("refused")

    monkeypatch.setattr(sqlite3, "connect", refuse)
    with pytest.raises(AssertionError, match="refused"):
        Ledger(":memory:")
    assert opened == [":memory:"]
