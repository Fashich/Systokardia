# Contributing

This document is the procedure for changing this repository. It applies to the maintainer and to outside contributors alike.

## Purpose

Keep history clean and make every change traceable to one reason.

## Scope

All code, documentation, and configuration changes.

## Branch model

| Branch | Purpose | Created from | Merged into |
|---|---|---|---|
| `main` | Stable releases, tagged `vX.Y.Z` | - | - |
| `develop` | Integration | `main` | `main` via release PR |
| `feat/<name>` | New feature | `develop` | `develop` |
| `fix/<name>` | Bug fix | `develop` | `develop` |
| `docs/<name>` | Documentation | `develop` | `develop` |
| `refactor/<name>` | Behavior-preserving cleanup | `develop` | `develop` |
| `test/<name>` | Tests | `develop` | `develop` |
| `perf/<name>` | Performance work | `develop` | `develop` |
| `build/<name>`, `ci/<name>`, `chore/<name>` | Tooling, CI, maintenance | `develop` | `develop` |
| `case/<name>` | Case-study report | `develop` | `develop` |
| `exp/<id>-<name>` | Throwaway research experiment | `develop` | never merged |
| `release/vX.Y.Z` | Release stabilisation | `develop` | `main` and `develop` |
| `hotfix/<name>` | Urgent fix on a release | `main` | `main` and `develop` |

Names are lowercase, hyphen-separated, at most 50 characters.

## Commit rules

Conventional Commits: `type(scope): subject`. English, imperative mood, lowercase subject, at most 72 characters, no trailing period. One purpose per commit. No attribution trailers.

## Development setup

Python 3.12 or newer is required. The project uses [uv](https://docs.astral.sh/uv/); plain `pip` works as a fallback.

With uv:

```
uv sync
uv run python scripts/check.py
```

With pip, inside a virtual environment:

```
python -m venv .venv
python -m pip install --upgrade pip
python -m pip install -e . --group dev
python scripts/check.py
```

`scripts/check.py` runs the format check, lint, type check, and tests with coverage. It is the same gate CI uses. The known-answer suite takes one to two minutes of it; `pytest -m "not slow"` skips it while you work, but the gate always runs it.

Enable the versioned git hooks once per clone:

```
git config core.hooksPath .githooks
```

`commit-msg` checks the Conventional Commits subject (at most 72 characters), `pre-commit` checks the branch name and runs format and lint, and `pre-push` runs the full gate. `--no-verify` skips them in an emergency; CI still enforces the gate. A personal hook can be chained by saving it as `.git/hooks/commit-msg.local`.

## Steps

1. Branch: `git switch develop; git pull; git switch -c feat/<name>`.
2. Commit atomically. The `commit-msg` hook checks the message; the `pre-commit` hook rejects commits on branches that do not match the naming pattern, including `main` and `develop`.
3. Push and open a pull request into `develop`. The PR title follows Conventional Commits.
4. Run `python scripts/check.py` before pushing. CI runs the same steps on Windows and Linux, with Python 3.12 and 3.13, and every check must be green before merge.
5. Self-review the diff, then merge: rebase-and-merge for atomic commits, squash for noisy branches. Delete the branch.
6. Release: cut `release/vX.Y.Z` from `develop`, allow only fixes, docs, and version bumps, open a PR into `main` (merge commit), tag `vX.Y.Z`, merge back into `develop`.
7. Hotfix: branch from `main`, PR into `main`, tag a patch version, merge into `develop`.

## Exceptions

| Scenario | Action |
|---|---|
| Commit made on `develop` or `main` by mistake | `git switch -c fix/<name>`, then `git switch develop` and `git reset --hard origin/develop` (check for uncommitted work first) |
| Branch behind `develop` | `git fetch origin; git rebase origin/develop` |
| Wrong message, not pushed | `git commit --amend` |
| Wrong message, pushed to a personal branch | `git push --force-with-lease`, never on `main` or `develop` |
| Secret committed | Revoke the credential first, then rewrite history |

## Metrics

| Metric | Target |
|---|---|
| Direct commits to `main` or `develop` | 0 |
| Commits following Conventional Commits | 100% |
| PRs merged with green CI | 100% |
| Attribution trailers in history | 0 |

## Related documents

`README.md`, `docs/ARCHITECTURE.md`, `docs/METHODOLOGY.md`, `docs/DATA_SOURCES.md`.
