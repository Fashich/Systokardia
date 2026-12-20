"""Labeled observations: when each observation is known and when its label's horizon closes.

Every validation split works on this structure (P1-08, shared with P1-09 and P1-10). Times are
integers in one unit chosen by the caller, for example microseconds since the epoch or a plain
observation index; only their order and differences matter.

The label of observation ``i`` uses the information in the half-open interval
``(obs_time[i], label_end[i]]``: it is decided after the observation and closes at the label end.
Two labels share information only if these intervals intersect. For a return series the label
of each observation ends at the next observation (:meth:`LabeledObservations.from_next`), so
neighbouring returns touch but do not share information.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from systokardia.core.errors import DataError

IntArray = npt.NDArray[np.int64]


def _as_times(values: npt.ArrayLike, name: str) -> IntArray:
    array = np.asarray(values)
    if array.ndim != 1:
        raise DataError(f"{name} must be one-dimensional, got {array.ndim} dimensions")
    if array.size and not np.issubdtype(array.dtype, np.integer):
        raise DataError(f"{name} must hold integer times, got {array.dtype}")
    out = array.astype(np.int64, copy=True)
    out.flags.writeable = False
    return out


@dataclass(frozen=True, eq=False)
class LabeledObservations:
    """Observation times and label end times, one pair per observation, in time order.

    Raises:
        DataError: if the arrays are empty, not one-dimensional integer arrays of the same
            length, if observation times are not strictly increasing, or if a label ends before
            its observation time.
    """

    obs_time: IntArray
    label_end: IntArray

    def __post_init__(self) -> None:
        obs_time = _as_times(self.obs_time, "obs_time")
        label_end = _as_times(self.label_end, "label_end")
        if obs_time.size == 0:
            raise DataError("labeled observations need at least one observation")
        if obs_time.size != label_end.size:
            raise DataError(
                f"obs_time and label_end must have the same length, got {obs_time.size} "
                f"and {label_end.size}"
            )
        if np.any(np.diff(obs_time) <= 0):
            raise DataError("observation times must be strictly increasing")
        early = np.flatnonzero(label_end < obs_time)
        if early.size:
            raise DataError(
                f"the label of observation {int(early[0])} ends before its observation time"
            )
        object.__setattr__(self, "obs_time", obs_time)
        object.__setattr__(self, "label_end", label_end)

    @classmethod
    def from_next(cls, times: npt.ArrayLike, last_label_end: int) -> LabeledObservations:
        """Labels that end at the next observation, as for a return series.

        The last observation has no next one, so its label end is given explicitly.
        """
        obs_time = _as_times(times, "times")
        label_end = np.append(obs_time[1:], np.int64(last_label_end))
        return cls(obs_time, label_end)

    def __len__(self) -> int:
        return int(self.obs_time.size)

    def window(self, indices: IntArray) -> tuple[int, int]:
        """The information interval ``(start, end]`` of a group of observations.

        It runs from the earliest observation time to the latest label end in the group.
        """
        return int(self.obs_time[indices].min()), int(self.label_end[indices].max())

    def overlapping(self, indices: IntArray, start: int, end: int) -> IntArray:
        """The observations among ``indices`` whose label interval meets ``(start, end]``."""
        lower = np.maximum(self.obs_time[indices], start)
        upper = np.minimum(self.label_end[indices], end)
        return indices[lower < upper]
