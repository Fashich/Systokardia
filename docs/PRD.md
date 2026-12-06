# Systokardia: Product Requirements Document

**Tagline:** auditable risk research lab

| Field | Value |
|---|---|
| Version | 0.1 (draft) |
| Date | 2026-12-06 |
| Owner | Ahmad Fashich Azzuhri Ramadhani (Fashich) |
| Repository | https://github.com/Fashich/Systokardia |
| License | MIT |
| Status | Pre-alpha, planning |

---

## 1. Summary

Systokardia is a local-first research platform for risk and signal analytics. It does three things:

1. Applies methods from cardiac signal analysis (heart rate variability, entropy, regime change detection) to financial time series.
2. Wraps every experiment in a validation framework built to resist backtest overfitting.
3. Records each run in a reproducibility ledger, so any result can be audited and re-run.

A second domain pack applies survival analysis and actuarial simulation to cardiovascular risk and health-insurance cost. Its purpose is to show that the same validation and audit core works across domains.

The platform runs as a CLI, as a terminal UI inside PowerShell or any terminal, and as a web UI. It is a research tool only. It does not execute orders and it does not give investment or medical advice.

## 2. Problem statement

- Backtests are easy to overfit. Many published or portfolio-grade strategies report one Sharpe ratio with no trial count, no purging of leaked samples, and no uncertainty interval.
- Risk models in different domains (market risk, health cost) rarely share a common validation and audit standard.
- Experiments are often not reproducible, because data version, parameters, random seed, and code version are not stored together.
- Cross-domain method transfer (for example, borrowing signal-analysis tools from cardiology) is usually presented without a fair test against simple baselines.

## 3. Goals and non-goals

### Goals

| ID | Goal |
|---|---|
| G1 | Provide a validation harness that reports overfitting-aware statistics by default (CPCV, Deflated Sharpe Ratio, PBO, bootstrap intervals, multiple-testing correction). |
| G2 | Provide a reproducibility ledger that records data hash, config, seed, code version, and trial count for every run, and can verify a run by re-execution. |
| G3 | Provide a Market ECG toolkit: HRV-analog metrics, entropy, fractal scaling, and anomaly and regime-break detection on financial series, tested against honest baselines. |
| G4 | Provide a tail-risk toolkit: VaR and Expected Shortfall with backtests, Extreme Value Theory, regime models, copula dependence, and stress scenarios. |
| G5 | Provide a Cardio-Actuarial pack: survival analysis, calibration, decision curve analysis, claims simulation, and a fairness audit, on public or synthetic data only. |
| G6 | Ship three front ends over one core: CLI, TUI, and web UI, with no duplicated business logic. |
| G7 | Publish at least three reproducible case-study reports that a reviewer can re-run with one command. |

### Non-goals

- Live trading, order routing, or any connection to a brokerage account.
- Investment, trading, or medical advice.
- Real patient data or any personally identifiable information.
- Low-latency or high-frequency infrastructure.
- Multi-user hosting, accounts, or a SaaS deployment.
- Native mobile apps.

## 4. Users and personas

| Persona | Need | Success looks like |
|---|---|---|
| P1: Reviewer (hiring or research lead) | Judge rigor quickly | Reads the README and one case-study report, reruns it with one command, sees identical ledger hashes |
| P2: Researcher (primary user, the owner) | Run and compare many experiments without fooling himself | Every trial is counted, every result carries uncertainty, negative results are kept |
| P3: Contributor | Understand structure and extend a pack | Clear module boundaries, documented extension points, passing CI |

## 5. Scope and phasing

| Phase | Version | Content | Exit criteria |
|---|---|---|---|
| 0 | v0.0.x | Repo foundation: packaging, CI on Windows and Linux, lint and type checks, data layer skeleton, ledger skeleton, CLI skeleton | CI green, `systokardia --help` works, ledger records a trivial run |
| 1 | v0.1 to v0.3 | Core, validation harness, Market ECG, tail-risk basics, CLI, TUI, minimal web UI | Two Market case-study reports reproduced by one command each; validation suite passes its own known-answer tests |
| 2 | v0.4 to v0.6 | Cardio-Actuarial pack, fairness audit, claims simulation, report export | One Cardio case-study report; HRV implementation verified against public ECG reference data |
| 3 | v1.0 | Hardening, documentation site, packaging for `pipx` and `uv tool`, release | Documentation complete, install-to-first-result under five minutes on a clean Windows machine |

Phases are quality-gated, not date-gated. A phase closes only when its exit criteria are met.

## 6. Functional requirements

Priority: P0 (must), P1 (should), P2 (could).

### 6.1 Data layer (FR-D)

| ID | Requirement | Pri | Phase |
|---|---|---|---|
| FR-D1 | Fetch and cache public market data from configured providers into Parquet, queried through DuckDB | P0 | 1 |
| FR-D2 | Every dataset is content-hashed on write; the hash is stored in the ledger | P0 | 1 |
| FR-D3 | Support time bars and information-driven bars (volume, dollar, tick imbalance) built from trade or kline data | P1 | 1 |
| FR-D4 | Provide a synthetic data generator with known ground truth, used for known-answer tests | P0 | 1 |
| FR-D5 | Provide loaders for public cardiac and mortality datasets (see section 11) | P1 | 2 |

### 6.2 ECG toolkit (FR-E), module `systokardia.ecg`

| ID | Requirement | Pri | Phase |
|---|---|---|---|
| FR-E1 | Build an interval series from a market series (bar durations on event-time bars, or intervals between threshold events) | P0 | 1 |
| FR-E2 | Time-domain metrics: SDNN-analog, RMSSD-analog, pNN-analog, with documented definitions | P0 | 1 |
| FR-E3 | Frequency-domain metrics on unevenly sampled series (Lomb-Scargle band power, LF/HF-analog) | P1 | 1 |
| FR-E4 | Nonlinear metrics: Poincare SD1 and SD2, sample entropy, approximate entropy, DFA scaling exponent, Hurst exponent | P0 | 1 |
| FR-E5 | Rolling-window computation with explicit window and step, no look-ahead | P0 | 1 |
| FR-E6 | Reference implementation check: the same functions run on public ECG RR data and match published reference values within a stated tolerance | P0 | 2 |

### 6.3 Ectopic module (FR-X), module `systokardia.ectopic`

| ID | Requirement | Pri | Phase |
|---|---|---|---|
| FR-X1 | Outlier event detection using robust statistics (median/MAD) | P0 | 1 |
| FR-X2 | Regime-break detection: CUSUM and a Bayesian online change-point method | P1 | 1 |
| FR-X3 | HMM-based regime labeling with model selection (BIC) | P1 | 1 |
| FR-X4 | Every detector exposes precision, recall, and detection delay on synthetic data with known breaks | P0 | 1 |

### 6.4 Validation harness (FR-V), module `systokardia.validation`

| ID | Requirement | Pri | Phase |
|---|---|---|---|
| FR-V1 | Walk-forward evaluation with configurable train, test, and gap sizes | P0 | 1 |
| FR-V2 | Purged k-fold and Combinatorial Purged Cross-Validation (CPCV) with embargo | P0 | 1 |
| FR-V3 | Deflated Sharpe Ratio, using the trial count read from the ledger | P0 | 1 |
| FR-V4 | Probability of Backtest Overfitting via combinatorially symmetric cross-validation | P0 | 1 |
| FR-V5 | Stationary bootstrap confidence intervals for performance statistics | P0 | 1 |
| FR-V6 | Multiple-testing correction (Holm, Benjamini-Hochberg) across a hypothesis family | P1 | 1 |
| FR-V7 | Minimum backtest length estimate for a target Sharpe | P2 | 1 |
| FR-V8 | Baseline comparison is mandatory: every ECG-based signal is reported against realized volatility, GARCH-family, and a naive benchmark | P0 | 1 |
| FR-V9 | A validation report summarizes all of the above in one document, with pass, warn, and fail flags | P0 | 1 |

### 6.5 Tail-risk toolkit (FR-R), module `systokardia.risk`

| ID | Requirement | Pri | Phase |
|---|---|---|---|
| FR-R1 | VaR and Expected Shortfall: historical, parametric, filtered historical simulation | P0 | 1 |
| FR-R2 | VaR backtests: Kupiec and Christoffersen tests | P0 | 1 |
| FR-R3 | Extreme Value Theory: peaks-over-threshold with GPD fit, threshold diagnostics | P1 | 1 |
| FR-R4 | Dependence: Student-t, Clayton, and Gumbel copulas for multi-asset tail dependence | P2 | 2 |
| FR-R5 | Stress scenarios defined in config and replayed deterministically | P1 | 2 |

### 6.6 Reproducibility ledger (FR-L), module `systokardia.ledger`

| ID | Requirement | Pri | Phase |
|---|---|---|---|
| FR-L1 | Each run writes an immutable record: run id, timestamp, dataset hashes, config hash, random seed, package versions, git commit, metrics | P0 | 0 |
| FR-L2 | Each record belongs to a hypothesis family; the family trial count is queryable | P0 | 1 |
| FR-L3 | `ledger verify <run>` re-executes a run and compares result hashes | P0 | 1 |
| FR-L4 | Hypotheses can be registered before a run (pre-registration), and reports show which results were pre-registered | P1 | 1 |
| FR-L5 | Ledger is stored locally (DuckDB or SQLite), append-only by API design, and exportable to JSON | P0 | 0 |

### 6.7 Cardio-Actuarial pack (FR-C), module `systokardia.pack.cardio`

| ID | Requirement | Pri | Phase |
|---|---|---|---|
| FR-C1 | Kaplan-Meier and Cox proportional hazards with Schoenfeld residual checks | P0 | 2 |
| FR-C2 | Competing-risk analysis (cause-specific hazards, Fine-Gray) | P1 | 2 |
| FR-C3 | Discrimination and calibration: C-index, time-dependent AUC, Brier score, calibration slope and intercept, calibration curves | P0 | 2 |
| FR-C4 | Decision curve analysis | P1 | 2 |
| FR-C5 | Claims simulation: Monte Carlo of claim frequency and severity on a synthetic insured portfolio, with documented assumptions | P0 | 2 |
| FR-C6 | Portfolio risk on claims: VaR and Expected Shortfall of aggregate claims, reusing the tail-risk toolkit | P0 | 2 |
| FR-C7 | Fairness audit: calibration and error rates by group (age band, sex), reported with intervals | P0 | 2 |
| FR-C8 | Model card generated per trained model: data, intended use, limits, metrics, fairness results | P0 | 2 |
| FR-C9 | Explainability for a gradient-boosted comparator (SHAP), clearly separate from the survival models | P2 | 2 |

### 6.8 Interfaces (FR-I)

| ID | Requirement | Pri | Phase |
|---|---|---|---|
| FR-I1 | CLI covers every core capability; output is human-readable by default and JSON with `--json` | P0 | 1 |
| FR-I2 | TUI: dashboard, data browser, ECG view (signal with metric panels), validation report, ledger browser | P0 | 1 |
| FR-I3 | TUI can also be served in a browser through the TUI framework's own web mode | P2 | 2 |
| FR-I4 | Local API (REST, OpenAPI) bound to 127.0.0.1 by default | P0 | 1 |
| FR-I5 | Web UI with the same views as the TUI, plus interactive charts and report export (HTML, PDF) | P0 | 1 minimal, 3 full |
| FR-I6 | One command runs a named case study end to end and writes its report | P0 | 1 |

## 7. Methodology notes

### 7.1 Market ECG: how the cardiology analogy is defined

The analogy is only useful if each term has a precise market definition. The proposed mapping:

| Cardiac concept | Market analog (to be tested, not assumed) |
|---|---|
| Heartbeat | One information-driven bar (dollar, volume, or tick-imbalance bar) |
| RR interval | Clock-time duration of each information-driven bar |
| SDNN | Standard deviation of bar durations in a window |
| RMSSD | Root mean square of successive duration differences |
| pNN50 | Share of successive duration differences above a threshold |
| Poincare SD1, SD2 | Short-term and long-term spread of the duration return map |
| LF/HF power | Lomb-Scargle band power ratio on the duration series |
| Sample entropy, DFA | Same estimators applied to durations and to returns |
| Ectopic beat | Detected outlier event |
| Arrhythmia | Detected regime break or loss of regularity |

### 7.2 Research hypotheses

- **H1:** Variability and entropy metrics of the bar-duration series carry information about subsequent realized volatility beyond a realized-volatility baseline.
- **H2:** Loss of duration regularity precedes or coincides with regime breaks detected by independent methods.

Hypotheses are registered in the ledger before testing. A null result is a valid and publishable outcome. The project reports it with the same prominence as a positive result.

### 7.3 Validation principles

- No look-ahead: all rolling features use only past data at each timestamp.
- Purge and embargo around every test fold.
- Trial count is real: the Deflated Sharpe Ratio reads the number of trials from the ledger, so exploration cannot be hidden.
- Every reported statistic carries an uncertainty interval.
- Every signal is compared with baselines (FR-V8).

### 7.3.1 Known-answer tests

Each estimator is first run on synthetic data where the true answer is known (for example, an AR process with a known Hurst exponent, a series with planted regime breaks, a strategy with zero true edge tested over many random trials). The validation harness must flag the zero-edge strategy as non-significant at the expected rate.

### 7.4 Cardio-Actuarial pack principles

- Survival analysis needs time-to-event data. Datasets with only a binary label are used for classification baselines, not for survival claims.
- Cost and tariff parameters in claims simulation are explicit assumptions in a config file. They are not presented as real insurer or national-scheme figures unless a public source is cited.
- Group-level fairness metrics are reported for audit. Protected attributes are never used as pricing inputs.

## 8. Non-functional requirements

| Area | Requirement |
|---|---|
| Reproducibility | Same data, config, seed, and code version produce identical result hashes. Randomness only through a seeded generator owned by the ledger run. |
| Platform | Windows first (PowerShell), Linux and macOS supported. Python 3.12 or newer. |
| Install | `pipx install` or `uv tool install` from the repository; first result within five minutes on a clean machine. |
| Performance | Targets set after benchmarking; hot loops use vectorized code or Numba. Report benchmark numbers in the docs. |
| Testing | Unit tests, property-based tests for estimators, known-answer tests, regression tests on case studies. Coverage target for core modules is 85 percent or higher. |
| Quality gates | Lint, format, and static typing in CI. Pre-commit hooks locally. |
| Security | API binds to localhost by default. No secrets in the repository. Input validation on all API and CLI inputs. Dependency audit in CI. No code execution from user-supplied strategy files in Phase 1. |
| Privacy | Public or synthetic data only. No personal data stored or logged. |
| Accessibility | Web UI keyboard navigable, sufficient color contrast, charts have text equivalents. |
| Documentation | README, quickstart, methodology pages, API reference, and each case study as a standalone report. |
| Licensing | Permissive license (MIT). Avoid copying code from copyleft projects. Third-party dataset licenses recorded in `docs/DATA_SOURCES.md`. |

## 9. Architecture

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

### Proposed stack

| Layer | Choice | Reason |
|---|---|---|
| Language | Python 3.12+ | Scientific ecosystem, owner familiarity |
| Numerics | NumPy, SciPy, Polars, Numba | Speed on rolling computations |
| Statistics | statsmodels, lifelines, arch, hmmlearn | Maintained implementations of survival, time-series, and regime models |
| Storage | Parquet and DuckDB | Columnar, local, fast analytical queries |
| Config and types | Pydantic | Validated, hashable configs |
| CLI | Typer and Rich | Typed commands, readable output |
| TUI | Textual | Runs in PowerShell, can also be served to a browser |
| API | FastAPI | Typed, OpenAPI generated |
| Web | React or Preact, TypeScript, Vite, Tailwind | Owner familiarity, component reuse |
| Charts | A lightweight canvas chart library, evaluated in Phase 1 | Handles large series |
| Tooling | uv, ruff, mypy, pytest, hypothesis, pre-commit, GitHub Actions | Standard quality gates |

Stack choices are provisional and recorded as decisions in `docs/adr/` when finalized.

### Proposed repository layout

```
Systokardia/
  pyproject.toml
  README.md
  LICENSE
  docs/
    PRD.md
    DATA_SOURCES.md
    adr/
  src/systokardia/
    core/          config, types, errors
    data/          providers, bars, cache
    ecg/
    ectopic/
    validation/
    risk/
    ledger/
    pack/
      market/
      cardio/
    cli/
    tui/
    api/
  web/
  tests/
  examples/
  data/            gitignored
```

## 10. Interface sketch

### CLI

```
systokardia init
systokardia data fetch <source> <symbol> --from --to
systokardia data ls
systokardia ecg run <dataset> --window --step
systokardia validate cpcv <run>
systokardia risk var <dataset> --method --level
systokardia ledger ls | show <run> | verify <run>
systokardia case run <name>
systokardia tui
systokardia serve
```

### TUI views

Dashboard, Data, ECG (price, interval series, metric panels), Validation report, Ledger browser, Cardio (survival curves, calibration).

### Web views

Same as TUI, plus interactive zoom on signals, comparison of runs, and HTML or PDF report export.

## 11. Data sources and licensing

Licensing is verified per dataset before use and recorded in `docs/DATA_SOURCES.md`.

| Domain | Candidate source | Use |
|---|---|---|
| Markets | Public exchange kline and trade data archives; public macro series | Bars, ECG metrics, tail risk |
| Cardiac signal | PhysioNet open-access ECG databases | Verify HRV implementation (FR-E6) |
| Cardiovascular outcomes | Public-use survey data with linked mortality follow-up (verify access terms) | Survival analysis |
| Cardiovascular classification | UCI heart disease datasets | Classification baseline only |
| Insurance portfolio | Synthetic generator with documented assumptions | Claims simulation |

Terms of use of any data provider are checked before automated fetching. Provider access is isolated behind an interface so a source can be swapped without touching the core.

## 12. Ethics, safety, and compliance

- Research only. Every interface shows a short disclaimer: not investment advice, not medical advice, no order execution.
- Health-related modeling uses public or synthetic data only. Outputs are population-level analytics, not individual diagnosis.
- Fairness audit and model cards are part of the Cardio pack, not optional extras.
- Results are reported with uncertainty and with the number of trials that produced them.
- Indonesian personal data protection rules are respected by design: the platform stores no personal data.

## 13. Success metrics and definition of done

| Metric | Target |
|---|---|
| Reproducibility | Re-running any case study reproduces the same ledger result hash |
| Known-answer tests | Zero-edge synthetic strategies flagged non-significant at the expected rate; planted regime breaks detected with reported precision, recall, and delay |
| HRV verification | Implementation matches public reference values within the stated tolerance |
| Case studies | Two Market reports by end of Phase 1, one Cardio report by end of Phase 2 |
| Quality | CI green on Windows and Linux, coverage target met on core modules |
| Onboarding | Install to first result in under five minutes on a clean Windows machine |
| Honesty | Each report states trial count, baselines, uncertainty, and any null result |

## 14. Risks and mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| Scope creep across two domains | Unfinished project | Phase gates, Cardio pack starts only after Phase 1 exit criteria |
| Cardiology analogy yields no signal | Weak headline result | Null result is an accepted deliverable; the validation harness and ledger remain the core value |
| False discoveries from many experiments | Misleading conclusions | Ledger trial counting, DSR, PBO, multiple-testing correction |
| Data license or terms-of-use limits | Blocked fetching or redistribution | Verify per source, isolate providers, never commit raw third-party data |
| Single maintainer with other academic commitments | Slow delivery | Quality-gated phases instead of fixed dates, small atomic commits, written ADRs |
| Performance on long series | Poor UX | Event-time bars, Numba hot paths, benchmarks tracked in CI |
| Overclaiming in reports | Credibility loss | Mandatory baselines and uncertainty in every report |

## 15. Open questions

1. Final choice of chart library for the web UI.
2. Which provider set to use for market data in Phase 1, after checking terms.
3. Whether the NHANES-linked mortality route or a different public survival dataset is the better fit for Phase 2.
4. Whether the strategy-definition format stays declarative in v1.0, or whether a sandboxed scripting layer is added later.
5. Whether to port any hot path to a compiled language after profiling.

## 16. Development workflow

1. Design prototypes of the TUI and web screens are produced before the corresponding implementation starts.
2. Implementation follows the phase plan, one small vertical slice at a time.
3. Commits follow Conventional Commits (`type(scope): subject`), are atomic, and are written in English. Allowed types: `feat`, `fix`, `docs`, `refactor`, `test`, `perf`, `build`, `ci`, `chore`.
4. Branches: `main` is stable; work happens on `feat/<name>`, `fix/<name>`, or `docs/<name>` and merges through pull requests.
5. Decisions with lasting impact are recorded as short ADRs in `docs/adr/`.
