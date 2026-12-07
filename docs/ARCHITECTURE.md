# Architecture

> Status: pre-alpha. This document describes the target design. Modules appear as they are implemented, and decisions that change the design are recorded in `docs/adr/`.

## Overview

Systokardia is a local-first research platform. One Python core holds all logic. The CLI, the terminal UI, and the local API are thin front ends over that core, and the web UI talks to the API. No business logic lives in a front end.

```
                 +----------------------------+
                 |  systokardia (Python core) |
                 |  data | ecg | ectopic      |
                 |  validation | risk         |
                 |  ledger | pack.market      |
                 |  pack.cardio               |
                 +--+--------+-----------+----+
                    |        |           |
              +-----+--+  +--+-----+  +--+----------+
              |  CLI   |  |  TUI   |  | FastAPI     |
              | Typer  |  | Textual|  | (localhost) |
              +--------+  +--------+  +------+------+
                                             |
                                      +------+------+
                                      |  Web UI     |
                                      | TypeScript  |
                                      +-------------+
```

## Modules

| Module | Responsibility |
|---|---|
| `core` | Configuration, shared types, errors |
| `data` | Data providers, information-driven bars, local cache, synthetic generators |
| `ecg` | Interval series and HRV-style metrics: time domain, frequency domain, nonlinear |
| `ectopic` | Outlier events, regime-break detection, regime labeling |
| `validation` | Walk-forward, purged and combinatorial cross-validation, Deflated Sharpe Ratio, PBO, bootstrap intervals, multiple-testing correction, validation reports |
| `risk` | VaR and Expected Shortfall, backtests, Extreme Value Theory, copulas, stress scenarios |
| `ledger` | Append-only record of every run, trial counting, verification by re-execution |
| `pack.market` | Market case studies built from the modules above |
| `pack.cardio` | Survival analysis, calibration, decision curves, claims simulation, fairness audit, model cards |
| `cli`, `tui`, `api` | Front ends over the core |

## Anatomy of a run

1. A config is validated and hashed.
2. Input datasets are read and content-hashed.
3. The run draws all randomness from a generator seeded by the ledger run, so results repeat.
4. Results and metrics are computed by the core modules.
5. The ledger appends one immutable record: run id, timestamp, dataset hashes, config hash, seed, package versions, git commit, metrics.
6. The trial count of the run's hypothesis family is read from the ledger, and the validation module uses it for the Deflated Sharpe Ratio.
7. `ledger verify <run>` re-executes a run and compares result hashes.

## Design rules

- No look-ahead. Rolling features use only data available at each timestamp.
- Randomness only through the seeded generator owned by the ledger run.
- The ledger is append-only by API design.
- The local API binds to `127.0.0.1` by default.
- Input is validated at every CLI and API boundary.
- Data providers sit behind one interface, so a source can be replaced without touching the core.
- Raw third-party data is never committed.

## Interfaces

CLI commands (planned):

```
systokardia init
systokardia data fetch --provider <name> --symbol <S> --month <yyyy-mm>
systokardia data ls | query <sql> --dataset <p/s/d> | inspect <csv>
systokardia data manifest --dataset <p/s/d> --month <m>... --title <t> --out <file>
systokardia data verify-manifest <file> [--dir <downloads>]
systokardia ecg run <dataset> --window --step
systokardia validate cpcv <run>
systokardia risk var <dataset> --method --level
systokardia ledger ls [--families] | show <run> | check | copy | verify <run>
systokardia hypothesis register <file> | ls | show <id>
systokardia case run <name>
systokardia tui
systokardia serve
```

The TUI offers a dashboard, a data browser, an ECG view, a validation report, a ledger browser, and a Cardio view. The web UI offers the same views plus interactive charts, run comparison, and report export.

## Technology

| Layer | Choice |
|---|---|
| Language | Python 3.12 or newer |
| Numerics | NumPy, SciPy, Polars, Numba |
| Statistics | statsmodels, lifelines, arch, hmmlearn |
| Storage | Parquet and DuckDB |
| Config and types | Pydantic |
| CLI | Typer and Rich |
| TUI | Textual |
| API | FastAPI |
| Web | React or Preact, TypeScript, Vite, Tailwind |
| Tooling | uv, ruff, mypy, pytest, hypothesis, pre-commit, GitHub Actions |

Decisions recorded in `docs/adr/` are final until superseded: [0001](adr/0001-ledger-storage.md) for ledger storage, [0002](adr/0002-run-identity-hashing-randomness.md) for run identity, hashing, and randomness, and [0003](adr/0003-python-tooling.md) for Python tooling. The remaining choices are provisional until recorded as ADRs.

## Repository layout

```
Systokardia/
  pyproject.toml
  README.md
  CONTRIBUTING.md
  LICENSE
  docs/            architecture, methodology, data sources, adr/
  src/systokardia/
    core/  data/  ecg/  ectopic/  validation/  risk/  ledger/
    pack/market/  pack/cardio/
    cli/  tui/  api/
  web/
  tests/
  examples/
  data/            gitignored
```
