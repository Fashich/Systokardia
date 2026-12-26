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
| `publish` | The static public bundle (`export-static`) and the shared canonical-JSON test vectors |
| `pack.market` | Market case studies built from the modules above |
| `pack.cardio` | Survival analysis, calibration, decision curves, claims simulation, fairness audit, model cards |
| `cli`, `tui`, `api` | Front ends over the core |

## Bars

`data.bars` builds bars from trades in chunks and keeps its state between chunks, so the bars are the same for any chunking, down to the last bit (sums run trade by trade in source order). The output table has the bar index, start and close time (int64 microseconds UTC, the times of the first and last trade), open, high, low, close, volume, dollar volume, trade count, the first and last aggregate trade id, and the longest pause between consecutive trades that ends in the bar, the pause from the last trade of the bar before it included (`max_pause_us`, bars version 2).

- **Volume and dollar bars** close on the first trade at which the summed quantity, or the summed price times quantity, reaches the threshold. A trade is never split.
- **Time bars** group trades by UTC clock bucket `[k * seconds, (k + 1) * seconds)`; `seconds` must divide a day. A bucket without trades gets no bar and is reported as a gap.
- **Tick imbalance bars** close on the first trade at which `|theta| >= E[T] * |E[b]|`, with `theta` the sum of trade signs in the bar. `E[T]` is clamped to `[min_expected_ticks, max_expected_ticks]` and `|E[b]|` has the floor `min_abs_imbalance`. The threshold is fixed while a bar is open. At each close, `E[T]` and `E[b]` move towards the bar length and `theta` over the bar length with EWMA weight `2 / (span + 1)`. Initial values are config.
- **Trade signs**: `is_buyer_maker` true means the seller was the aggressor, sign -1, else +1. The tick rule uses the sign of the price change, the previous sign when the price is unchanged, and 0 before the first change. Sign rule `auto` picks the tick rule when `is_buyer_maker` has any empty value in the input, decided over the whole input before building, and the resolved rule is what is hashed and recorded.
- Thresholds are config (they enter the config hash) and are never fitted on the trades being built. `suggest_threshold` works only on a calibration segment passed in: never pass evaluation data to it (ADR 0005 decision 2).
- What is left at the end is the partial bar. It is reported and never emitted as a bar. For time bars the last bucket is always partial.

`data bars` reads a range of cached months as one stream, so state carries across month boundaries and a bar spanning two months stays whole. The bar dataset is named `bars-<kind>-<8 hex>` after its identity, the SHA-256 of the bar config, the ordered source months with their content hashes, and the range. It is stored one file per UTC month of the close time, each with a dataset record that carries the identity, config, sources and report.

## Synthetic data

`data.synthetic` generates test data with known truth from named seeded streams: fractional Gaussian noise with a given Hurst exponent (exact, by circulant embedding), ACD(1,1) trade durations, normal series with mean and sd breaks at planted indices, and zero-edge strategy returns. Durations (or a fixed spacing) and log price increments combine into the trade table of the provider interface, so the bar builders accept it. `data synthetic --config <file>` stores such a dataset per UTC month under provider `synthetic`, with a name starting `synthetic-`, `synthetic = true` in the ledger record, and the config, its hash, the seed and the truth in the provenance. The ledger refuses a record whose flag, provider and name disagree. Bars built from synthetic trades are synthetic too. `data.publication.check_exportable` refuses every synthetic dataset, and the static export uses it (ADR 0009 decision 6). The zero-edge known-answer run (`synthetic-zero-edge`, family `ka-zero-edge`) has a registered runner, so `ledger verify` can re-execute it.

`runs.validation_checks` (P1-18) holds the known-answer checks of the validation harness. `record_validation_check` runs one and records it as a `known_answer` run in family `ka-validation`, with every measured rate and a `passed` metric; the ids of those runs are what the `known_answers` section of the validation report reads. `SUITE` holds the published sizes. The checks have registered runners, so `ledger verify` can re-execute them.

## Public bundle

`systokardia export-static --out <dir>` writes the deterministic bundle the public site serves (ADR 0009 decision 4). It holds the hash-chained ledger records exactly as hashed, the provenance of each dataset, `manifest.json` with every file's SHA-256 and a bundle hash, and `ATTRIBUTION.md` and `NOTICE.md` built from the publication registry in `data.publication`. It is an allowlist: no Parquet, raw files or series. Because the chain cannot be published with records left out, the export refuses the whole ledger if any record is synthetic, is a known-answer run, comes from a provider without a publication policy, or holds a local path or name. `scripts/make_canonical_vectors.py` writes `tests/vectors/canonical_json.json`, which the browser verifier must also pass. Layout and rules: `docs/PUBLIC_BUNDLE.md`.

The bundle is exported locally and committed in `site/bundle/`, because CI has no ledger. `systokardia verify-static <dir>` checks a bundle without a ledger: only allowed files, every manifest hash, the bundle hash and the hash chain. The `pages-deploy` workflow verifies the committed bundle, builds the web app in `web/`, assembles its build with the bundle into one directory (`scripts/build_site.py`) and deploys it to Cloudflare Pages (`docs/DEPLOY.md`).

The public web app (`web/`, P1-40) is static: an Overview screen and a Verify screen in the app shell from the design handoff, with only the screens that exist listed in the rail. It loads the bundle at runtime and shows only values read from it; a missing or failing bundle is shown as a failure, never filled with sample values. The verifier parses JSON with its own parser that keeps every number's text, rebuilds canonical JSON (keys by Unicode code point, Python's ASCII escapes) and checks file hashes, the bundle hash, each record hash and each `prev_hash` link with WebCrypto SHA-256. Its Vitest suite runs the shared vectors in `tests/vectors/canonical_json.json` and the committed bundle.

## Market ECG

`ecg.intervals.IntervalSeries` (P1-19) is the validated, immutable object every ECG metric and detector takes instead of raw bars. It is built from the close time and longest trade pause of each bar, an `IntervalConfig` (variant, maximum pause, bar config; no defaults), the content hashes of the source and a `synthetic` flag. Intervals, gap and zero flags, segment ids, the valid mask, counts and the content hash are derived, so they cannot disagree. `build_interval_series` reads a bar table and refuses one with a missing bar. `ecg.calibration.calibrate_dollar_threshold` sets the bar size from a calibration range and returns it with its provenance. Neither reads data by itself: loading an evaluation segment stays behind the ledger guard. Definitions: ADR 0005.

## Validation splits

`validation.labels.LabeledObservations` holds, for each observation, the time it is known and the time its label's horizon closes, as integers in one caller-chosen unit. The label of observation `i` uses the information in `(obs_time[i], label_end[i]]`, so two labels share information only if these half-open intervals intersect; for a return series each label ends at the next observation. `validation.splits.Split` holds the train and test indices of one split plus the gap, purged and embargoed observations, for reporting. Splits are pure functions of the observations and a configuration.

`validation.walk_forward` (P1-08) builds rolling or anchored walk-forward folds from `WalkForwardConfig` (train, gap and test sizes and the step, in observations). Every training label must end by the time its test window starts; a gap shorter than the label horizon is refused with the gap that fold needs. `walk_forward_report` gives the fold ranges and how many observations were tested, skipped between test windows, or left after the last one, as versioned canonical JSON.

`validation.purged_kfold` (P1-09) cuts the observations into contiguous test folds and, for each, purges every other observation whose label interval meets the fold's information interval, then embargoes the next observations after the fold (`PurgedKFoldConfig`: number of folds, embargo in observations). `purge_and_embargo` works on any set of contiguous test groups, so CPCV reuses it. `purged_kfold_report` gives each fold's test range and how many observations were trained on, purged and embargoed.

`validation.cpcv` (P1-10) builds combinatorial purged cross-validation from `CpcvConfig` (`N` groups, `k` test groups per split, embargo): `C(N, k)` splits, each purged and embargoed around every run of test observations, and `C(N - 1, k - 1)` backtest paths, where path `p` takes for each group the `p`-th split that tests it. Configurations over `MAX_SPLITS` (10,000) splits are refused. `cpcv_report` gives the group ranges, each split's test groups and role sizes, and the paths.

`validation.bootstrap` (P1-11) gives stationary bootstrap percentile intervals for the mean, standard deviation or Sharpe ratio of a series (`BootstrapConfig`). Draws come from a named stream of the run's `RunRng`, and the result records the seed, stream and block length used, so it is reproducible. When the input cannot support an interval (too few observations, a constant series), the method returns `validation.results.NotComputable` with the reason instead of a number; later validation methods use the same type.

`validation.dsr` (P1-12) computes the deflated Sharpe ratio. `ledger_trials` reads the trial count and the variance of the stored trial statistics for a recorded run from the ledger, as the family stood when the run was recorded; `deflated_sharpe_for_run` combines it with the run's returns. The ledger is only read.

`validation.pbo` (P1-13) estimates the probability of backtest overfitting from a matrix of trial returns. The report includes the logit of every combination and the in-sample against out-of-sample degradation.

`validation.multiple_testing` (P1-14) adjusts a set of named p-values with Holm or Benjamini-Hochberg and decides each test at a given `alpha`. The method names match the `multiple_testing` field of a registration.

`validation.min_length` (P1-15) gives the minimum track record length for observed moments and the minimum backtest length for a number of trials and a target Sharpe ratio. It reuses the moments and the expected maximum of `validation.dsr`.

`validation.baselines` (P1-16) holds the baseline variance forecasters behind one interface: `fit` on training data, then `one_step` forecasts that use only earlier observations. `out_of_sample` runs a forecaster over walk-forward splits. `validation.garch` estimates the GARCH models with SciPy, and `validation.forecast_comparison` has the losses and the Diebold-Mariano test. `validation.calibration` (P1-43) has the Mincer-Zarnowitz calibration test.

`validation.report` (P1-17) builds the validation report of a recorded trial: the nine sections below, each with a flag, the rule and thresholds behind it, and the raw numbers.

| Section key | Input | Headline numbers |
|---|---|---|
| `walk_forward` | returns and walk-forward folds | `pooled_mean_return`, `positive_share` |
| `cross_validation` | one return series per CPCV path, optionally the purged k-fold series | `quantile_sharpe`, `median_sharpe` |
| `deflated_sharpe` | returns of the run, trials from the ledger | `dsr`, `n_trials` |
| `pbo` | returns of every trial | `pbo`, `n_trials_given`, `n_trials_in_ledger` |
| `bootstrap` | returns of the run | `sharpe`, bounds in `table` |
| `multiple_testing` | named tests on returns or forecast losses | `p_value`, `adjusted_p_value` |
| `baselines` | losses or returns of the candidate and each baseline | `n_beaten`, `n_beaten_significantly` |
| `calibration` | realized values and point forecasts, with their kind | `p_value`, `intercept`, `slope` and their standard errors |
| `known_answers` | ids of `known_answer` runs with a `passed` metric | `n_checks`, `n_failed` |

- **Schema.** `ValidationReport` is versioned canonical JSON and is what the API will serve. Top level: `validity`, `overall`, `scope_note`, `run`, `config` and its hash, `thresholds_version` and `thresholds_hash`, `trials`, `registration`, `returns_hash` and `sections`. A section has `key`, `title`, `status` (`pass`, `warn`, `fail`, `not_run`, `not_applicable`), `reason` (only for the last two), `rule`, `thresholds`, `numbers` and `table`.
- **Study type.** `ReportSettings.study` is `returns` or `forecast`. A forecast study may not supply returns, and its return sections are `not_applicable`. The schema refuses a report whose `not_applicable` sections do not follow from the study type and the thresholds, or whose `scope_note` leaves one out.
- **Costs.** Callers pass gross returns with turnover (`validation.costs.TradedReturns`) and a `CostModel`, which has no defaults. The report computes the net returns itself. If the run recorded a `returns_hash` or `statistic`, it must match the net returns.
- **Thresholds.** `validation.thresholds` holds the published versions. A version never changes, and a test pins the hash of each one.
- **Storage.** `record_report` appends a run of kind `report`, which never counts as a trial, and writes `results/<run id>.json`, whose SHA-256 is the ledger's result hash. `systokardia report show` checks that hash before it prints. Reports have no registered runner yet, so `ledger verify` calls them not re-executable.

## Anatomy of a run

1. A config is validated and hashed.
2. Input datasets are read and content-hashed.
3. The run draws all randomness from a generator seeded by the ledger run, so results repeat.
4. Results and metrics are computed by the core modules.
5. The ledger appends one immutable record: run id, timestamp, dataset hashes, config hash, seed, package versions, git commit, metrics.
6. The trial count of the run's hypothesis family is read from the ledger, and the validation module uses it for the Deflated Sharpe Ratio.
7. `ledger verify <run>` checks the hash chain, re-executes the run from its stored config, seed and cached datasets, and compares the result hash and every metric with the record. Only run kinds with a registered runner (`systokardia.runs`) can be re-executed; others are reported as not re-executable. A completed re-execution is recorded as a `verify` run, which never counts as a trial. A changed code version is shown as a warning. Exit codes: 0 pass, 1 fail or broken chain, 2 not re-executable.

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
systokardia data fetch --provider <name> (--symbol <S> | --series <ecb key>) --month <yyyy-mm>
systokardia data fixture --series <ecb key> --month <m> --out <folder>
systokardia data ls | query <sql> --dataset <p/s/d> | inspect <csv>
systokardia data manifest --dataset <p/s/d> --month <m>... --title <t> --out <file>
systokardia data verify-manifest <file> [--dir <downloads>]
systokardia data bars --dataset <p/s/d> --from <m> --to <m> (--kind <k> --threshold <x> | --seconds <s> | --config <file>)
systokardia data synthetic --config <file>
systokardia ecg run <dataset> --window --step
systokardia validate cpcv <run>
systokardia risk var <dataset> --method --level
systokardia ledger ls [--families] | show <run> | check | copy | verify <run>
systokardia hypothesis register <file> | ls | show <id>
systokardia report show <run>
systokardia export-static --out <dir>
systokardia verify-static <dir>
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
    core/  data/  ecg/  ectopic/  validation/  risk/  ledger/  runs/  publish/
    pack/market/  pack/cardio/
    cli/  tui/  api/
  site/            bundle/ the committed public bundle
  web/             public web app (Vite, Preact, TypeScript); build in web/dist
  tests/           tests/vectors/ holds the shared canonical-JSON vectors
  scripts/
  examples/
  data/            gitignored
```
