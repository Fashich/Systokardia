"""Seeded randomness owned by a run.

No code in this package may use the global ``random`` module or legacy ``numpy.random`` state.
"""

from __future__ import annotations

import hashlib

import numpy as np

from systokardia.core.errors import ConfigError


class RunRng:
    """Source of named, independent random streams derived from one run seed."""

    def __init__(self, seed: int) -> None:
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ConfigError(f"seed must be a non-negative integer, got {seed!r}")
        self._seed = seed

    @property
    def seed(self) -> int:
        """The run seed."""
        return self._seed

    def generator(self, name: str) -> np.random.Generator:
        """Return a new generator at the start of the stream called ``name``.

        The stream depends only on the seed and the name, not on call order or on which other
        streams exist. Calling this twice with the same name returns two identical streams.
        """
        if not name:
            raise ConfigError("stream name must not be empty")
        key = int.from_bytes(hashlib.sha256(name.encode("utf-8")).digest()[:8], "big")
        sequence = np.random.SeedSequence(entropy=self._seed, spawn_key=(key,))
        return np.random.Generator(np.random.PCG64(sequence))
