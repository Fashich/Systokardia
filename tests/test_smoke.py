"""Smoke tests: the package imports and the entry point answers."""

from __future__ import annotations

import re

import pytest

from systokardia import __version__
from systokardia.cli.app import main

PEP440_SIMPLE = re.compile(r"^\d+\.\d+\.\d+(\.dev\d+|(a|b|rc)\d+)?$")


def test_version_is_well_formed() -> None:
    assert PEP440_SIMPLE.match(__version__)


def test_version_flag_prints_version(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--version"]) == 0
    assert capsys.readouterr().out.strip() == f"systokardia {__version__}"


def test_no_arguments_prints_notice(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([]) == 0
    assert "No commands are available yet" in capsys.readouterr().out
