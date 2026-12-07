"""Smoke tests: the package imports and the entry point answers."""

from __future__ import annotations

import re

from typer.testing import CliRunner

from systokardia import __version__
from systokardia.cli.app import app

PEP440_SIMPLE = re.compile(r"^\d+\.\d+\.\d+(\.dev\d+|(a|b|rc)\d+)?$")
runner = CliRunner()


def test_version_is_well_formed() -> None:
    assert PEP440_SIMPLE.match(__version__)


def test_version_flag_prints_version() -> None:
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert result.output.strip() == f"systokardia {__version__}"


def test_help_lists_command_groups() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "ledger" in result.output
    assert "data" in result.output
