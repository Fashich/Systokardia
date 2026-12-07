# Systokardia

**Auditable risk research lab.**

[![ci](https://github.com/Fashich/Systokardia/actions/workflows/ci.yml/badge.svg)](https://github.com/Fashich/Systokardia/actions/workflows/ci.yml)

Systokardia applies methods from cardiac signal analysis to financial time series, validates every experiment against backtest overfitting, and records each run in a reproducibility ledger so results can be audited and re-run.

> Status: pre-alpha. The project is in the planning phase and has no installable release yet.

## What it will do

- **Market ECG.** Heart rate variability style metrics, entropy, and fractal scaling on information-driven bars, plus anomaly and regime-break detection.
- **Validation harness.** Walk-forward, purged cross-validation with embargo (CPCV), Deflated Sharpe Ratio, Probability of Backtest Overfitting, bootstrap intervals, multiple-testing correction. Every signal is compared against baselines.
- **Tail risk.** VaR and Expected Shortfall with backtests, Extreme Value Theory, regime models, copula dependence, stress scenarios.
- **Reproducibility ledger.** Every run stores data hash, config, seed, code version, and trial count. Runs can be verified by re-execution.
- **Cardio-Actuarial pack.** Survival analysis, calibration, decision curve analysis, claims simulation, and a fairness audit on public or synthetic data.
- **Three interfaces over one core.** CLI, terminal UI (runs in PowerShell and other terminals), and a web UI.

## Documentation

- [Architecture](docs/ARCHITECTURE.md): modules, run anatomy, interfaces, stack
- [Methodology](docs/METHODOLOGY.md): validation principles, Market ECG definitions, references
- [Data sources](docs/DATA_SOURCES.md): datasets and license status
- [Contributing](CONTRIBUTING.md): branch model, commit rules, release steps

## Scope and safety

Systokardia is a research tool. It does not execute orders, it does not provide investment or medical advice, and it uses public or synthetic data only.

## Roadmap

| Phase | Focus |
|---|---|
| 0 | Repository foundation, CI, ledger and CLI skeleton |
| 1 | Core, validation harness, Market ECG, tail risk, CLI, TUI, minimal web UI |
| 2 | Cardio-Actuarial pack, fairness audit, report export |
| 3 | Hardening, documentation site, v1.0 release |

Phases close when their exit criteria are met, not on a fixed date.

## License

MIT. See [LICENSE](LICENSE).
