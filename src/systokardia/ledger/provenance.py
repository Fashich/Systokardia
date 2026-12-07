"""Code version stamped on every run."""

from __future__ import annotations

import subprocess
from pathlib import Path

from systokardia import __version__


def _git(args: list[str], cwd: Path) -> str | None:
    try:
        proc = subprocess.run(  # noqa: S603
            ["git", *args],  # noqa: S607
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout.strip()


def current_code_version() -> str:
    """Return the package version with the git commit and a dirty marker when available.

    Examples: ``0.0.1.dev0+g1a2b3c4d5e6f``, ``0.0.1.dev0+g1a2b3c4d5e6f.dirty``,
    ``0.0.1.dev0+unknown`` when git or the repository is not available.
    """
    root = Path(__file__).resolve().parent
    commit = _git(["rev-parse", "--short=12", "HEAD"], root)
    if not commit:
        return f"{__version__}+unknown"
    dirty = _git(["status", "--porcelain"], root)
    return f"{__version__}+g{commit}" + (".dirty" if dirty else "")
