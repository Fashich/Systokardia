"""Exception hierarchy shared by every module."""

from __future__ import annotations


class SystokardiaError(Exception):
    """Base class for errors raised on purpose by this package."""


class ConfigError(SystokardiaError):
    """A configuration or seed is invalid, or a value cannot be hashed canonically."""


class DataError(SystokardiaError):
    """An input dataset is missing, unreadable, or does not match its expected schema."""


class LedgerError(SystokardiaError):
    """A ledger operation failed or the ledger failed an integrity check."""


class GuardrailError(LedgerError):
    """A run was refused by the evaluation guardrail of ADR 0006 section 4."""
