"""Placing finished files without ever replacing an existing one."""

from __future__ import annotations

import os
from pathlib import Path


def place_new_file(temp: Path, target: Path) -> None:
    """Move ``temp`` to ``target``, which must not exist yet. ``temp`` may stay behind.

    A hard link fails if the target exists, so the check and the placement are one step.
    Where hard links are not available, an existence check and an atomic rename are used; with
    one writer at a time (ADR 0007 section 6) nothing can appear in between.

    Raises:
        FileExistsError: if ``target`` exists.
    """
    try:
        os.link(temp, target)
    except FileExistsError:
        raise
    except OSError:
        if target.exists():
            raise FileExistsError(target) from None
        os.replace(temp, target)
