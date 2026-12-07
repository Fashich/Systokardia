"""Canonical serialization and SHA-256 hashing.

The rules are fixed by ADR 0002. Changing them changes every configuration hash.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from systokardia.core.errors import ConfigError, DataError

CHUNK_SIZE = 1 << 20
DISPLAY_LENGTH = 8


def _default(obj: Any) -> Any:
    if isinstance(obj, BaseModel):
        return obj.model_dump(mode="json")
    raise TypeError(f"object of type {type(obj).__name__} is not JSON serializable")


def canonical_json(value: Any) -> str:
    """Serialize ``value`` to canonical JSON.

    Keys are sorted, separators are compact, non-ASCII characters are escaped, and NaN and
    infinity are rejected. Integers and floats stay distinct, so ``1`` and ``1.0`` differ.

    Raises:
        ConfigError: if the value cannot be serialized under these rules.
    """
    try:
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
            default=_default,
        )
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"value cannot be serialized canonically: {exc}") from exc


def sha256_hex(data: bytes) -> str:
    """Return the full SHA-256 hex digest of ``data``."""
    return hashlib.sha256(data).hexdigest()


def config_hash(config: Any) -> str:
    """Return the SHA-256 hex digest of the canonical JSON of ``config``."""
    return sha256_hex(canonical_json(config).encode("ascii"))


def file_hash(path: Path | str) -> str:
    """Return the SHA-256 hex digest of the raw bytes of a file, read in 1 MiB chunks.

    Raises:
        DataError: if the file cannot be read.
    """
    digest = hashlib.sha256()
    try:
        with Path(path).open("rb") as handle:
            while chunk := handle.read(CHUNK_SIZE):
                digest.update(chunk)
    except OSError as exc:
        raise DataError(f"cannot read {path}: {exc.strerror or exc}") from exc
    return digest.hexdigest()


def short_hash(digest: str, length: int = DISPLAY_LENGTH) -> str:
    """Return a display prefix of a digest. Never use it for comparison."""
    return digest[:length]
