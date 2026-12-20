"""A train and test split with the observations it left out, for reporting (P1-08)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from systokardia.validation.labels import IntArray


def _indices(values: IntArray | None = None) -> IntArray:
    out = np.array([] if values is None else values, dtype=np.int64)
    out.flags.writeable = False
    return out


@dataclass(frozen=True, eq=False)
class Split:
    """Observation indices of one split, each sorted and read-only.

    ``gap`` holds observations left out between training and test data on purpose (walk-forward),
    ``purged`` training observations removed because their labels overlap the test data, and
    ``embargoed`` training observations removed right after a test window. An observation is in
    at most one of the five arrays.
    """

    train: IntArray
    test: IntArray
    gap: IntArray = field(default_factory=_indices)
    purged: IntArray = field(default_factory=_indices)
    embargoed: IntArray = field(default_factory=_indices)

    def __post_init__(self) -> None:
        for name in ("train", "test", "gap", "purged", "embargoed"):
            object.__setattr__(self, name, _indices(getattr(self, name)))
