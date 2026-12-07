"""Run the local quality gate: format check, lint, type check, tests with coverage."""

from __future__ import annotations

import subprocess
import sys

STEPS: tuple[tuple[str, list[str]], ...] = (
    ("format", [sys.executable, "-m", "ruff", "format", "--check", "."]),
    ("lint", [sys.executable, "-m", "ruff", "check", "."]),
    ("types", [sys.executable, "-m", "mypy"]),
    ("tests", [sys.executable, "-m", "pytest", "--cov", "--cov-report=term-missing"]),
)


def main() -> int:
    """Run every step, keep going after a failure, and report which steps failed."""
    failed: list[str] = []
    for name, command in STEPS:
        print(f"== {name}: {' '.join(command[2:])}", flush=True)
        if subprocess.run(command, check=False).returncode != 0:
            failed.append(name)
    if failed:
        print(f"\nFAILED: {', '.join(failed)}")
        return 1
    print("\nAll checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
