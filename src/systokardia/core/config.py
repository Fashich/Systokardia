"""Base class for run configurations."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from systokardia.core.hashing import canonical_json, config_hash


class Config(BaseModel):
    """Immutable, closed configuration model.

    Unknown fields are rejected and instances cannot change after creation, so the hash of a
    configuration identifies exactly one set of settings.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    def canonical_json(self) -> str:
        """Return the canonical JSON of this configuration."""
        return canonical_json(self)

    def digest(self) -> str:
        """Return the full SHA-256 hex digest of this configuration."""
        return config_hash(self)
