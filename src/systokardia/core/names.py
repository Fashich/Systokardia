"""Names that become parts of file paths: providers, symbols, datasets and periods.

The patterns allow no dots, slashes or spaces, so a name can never step outside its folder.
"""

from __future__ import annotations

import re

from systokardia.core.errors import DataError

#: Provider, symbol and dataset names: ASCII letters, digits, ``_`` and ``-``, at most 64.
NAME_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$"
#: A calendar month, ``yyyy-mm``.
PERIOD_PATTERN = r"^[0-9]{4}-(0[1-9]|1[0-2])$"
#: Downloaded file names: like a name, but dots are allowed after the first character.
FILE_NAME_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$"

_NAME = re.compile(NAME_PATTERN)
_PERIOD = re.compile(PERIOD_PATTERN)
_FILE_NAME = re.compile(FILE_NAME_PATTERN)


def check_name(kind: str, value: str) -> str:
    """Return ``value`` if it is a safe path name, else raise ``DataError`` naming ``kind``."""
    if not _NAME.fullmatch(value):
        raise DataError(
            f"{kind} {value!r} is not a valid name (letters, digits, '_' and '-', at most 64)"
        )
    return value


def check_period(value: str) -> str:
    """Return ``value`` if it is a ``yyyy-mm`` month, else raise ``DataError``."""
    if not _PERIOD.fullmatch(value):
        raise DataError(f"period {value!r} must be a month written as yyyy-mm")
    return value


def check_file_name(value: str) -> str:
    """Return ``value`` if it is a safe file name (no folders, no ``..``), else raise."""
    if not _FILE_NAME.fullmatch(value) or ".." in value:
        raise DataError(
            f"file name {value!r} is not valid (letters, digits, '.', '_' and '-', at most 128)"
        )
    return value
