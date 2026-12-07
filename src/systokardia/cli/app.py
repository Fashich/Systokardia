"""Console entry point. A placeholder until the Typer application lands."""

from __future__ import annotations

import sys

from systokardia import __version__


def main(argv: list[str] | None = None) -> int:
    """Print the version, or a short notice when no command exists yet."""
    args = sys.argv[1:] if argv is None else argv
    if args and args[0] in {"--version", "-V"}:
        sys.stdout.write(f"systokardia {__version__}\n")
        return 0
    sys.stdout.write(
        f"systokardia {__version__}\nNo commands are available yet. See docs/ARCHITECTURE.md.\n"
    )
    return 0
