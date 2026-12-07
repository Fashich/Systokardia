# ADR 0003: Python tooling

- Status: Accepted
- Date: 2026-12-07

## Context

The project targets Windows first, with Linux and macOS supported. A new contributor should reach a green test run in minutes, and the same gate must run locally and in CI.

## Decision

- Python 3.12 or newer. CI tests 3.12 and 3.13.
- Packaging with `pyproject.toml`, the `hatchling` build backend, and a `src/` layout. The version lives in one file, `src/systokardia/_version.py`.
- [uv](https://docs.astral.sh/uv/) manages environments and the lock file `uv.lock`, which is committed. Plain `pip` works as a fallback using the `dev` dependency group (PEP 735).
- Ruff for linting and formatting. Mypy in strict mode, with the Pydantic plugin. Pytest with Hypothesis for property-based tests. Coverage target of 85 percent.
- `scripts/check.py` runs format check, lint, types, and tests in one command. CI runs the same script.
- GitHub Actions on `ubuntu-latest` and `windows-latest`.

## Alternatives considered

- Poetry or PDM. Both work, but uv is faster and covers environment, lock file, and Python installation in one tool.
- Black plus flake8 plus isort. Ruff replaces all three with one configuration.
- Make as the task runner. Not available on a clean Windows machine; a Python script is.

## Consequences

- Contributors need uv or a recent pip. The setup is documented in CONTRIBUTING.md.
- The lock file changes with every dependency change and is reviewed in pull requests.
