# Systokardia

**Auditable risk research lab.**

[![ci](https://github.com/Fashich/Systokardia/actions/workflows/ci.yml/badge.svg)](https://github.com/Fashich/Systokardia/actions/workflows/ci.yml)

Systokardia studies financial time series with methods from cardiac signal analysis, validates every experiment against backtest overfitting, and records each run in an append-only ledger whose records are linked by SHA-256 hashes, so results can be audited and re-run.

**Live site: https://systokardia.pages.dev**. It publishes the ledger and checks every hash in your browser.

## Status

Built so far:

- **Run ledger.** SQLite, append-only, with a SHA-256 hash chain over canonical JSON. Every run stores config hash, data hash, seed, code version and trial count; `ledger verify` re-executes a run and compares it with its record. Hypotheses are pre-registered before confirmatory runs.
- **Data layer.** Binance Vision monthly downloads checked against the provider's checksums, ECB euro reference rates over SDMX, normalization to Parquet, read-only DuckDB queries, and a provenance record for every dataset. A seeded synthetic generator with known truth serves tests and known-answer checks only.
- **Public record.** `export-static` writes a deterministic bundle of the ledger; the site verifies it in the browser.

There are **no research results yet**. No analysis run has been published, so neither this repository nor the site shows metrics, charts or scores. The validation harness, Market ECG and tail-risk modules come next.

## Try it

With [uv](https://docs.astral.sh/uv/) installed, one command clones the repository, installs it and runs the self-test (hashing and seeded randomness against pinned answers):

```powershell
git clone https://github.com/Fashich/Systokardia; cd Systokardia; uv run systokardia selftest
```

The self-test also records its outcome in your local ledger; `selftest --no-record` runs the same checks and writes nothing.

Then `uv run systokardia --help` lists the commands. The site can be built and previewed locally as described in [docs/DEPLOY.md](docs/DEPLOY.md).

## What the site does and does not show

It shows:

- the published ledger records, byte for byte as they were hashed;
- the provenance of each dataset: provider, source files and their checksums, row count, and the terms it was used under;
- a check you run in your browser that recomputes every file hash, the bundle hash, each record hash from canonical JSON and each link of the chain.

A passing check shows that the published ledger is internally consistent and unchanged since publication. It does not prove that the computations were run honestly.

It does not show:

- raw data, trades or bar series (Binance Vision data contributes provenance and aggregate results only);
- research results, forecasts, signals or scores;
- synthetic or simulated data;
- anything computed on a server: the site is static, with no accounts, no tracking and no third-party requests.

## Documentation

- [Architecture](docs/ARCHITECTURE.md): modules, run anatomy, interfaces, stack
- [Methodology](docs/METHODOLOGY.md): validation principles, Market ECG definitions, references
- [Data sources](docs/DATA_SOURCES.md): datasets and license status
- [Public bundle](docs/PUBLIC_BUNDLE.md): what the site publishes and how to verify it
- [Architecture decision records](docs/adr/)
- [Contributing](CONTRIBUTING.md): branch model, commit rules, release steps

## License

- Code: MIT. See [LICENSE](LICENSE).
- Reports, figures and aggregate results derived from Binance Vision data: [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), as the Binance Vision Dataset Terms require.

## Data attribution

- Market data: [Binance Vision](https://data.binance.vision/), under the Binance Vision Dataset Terms. Only provenance records and aggregate results are published; no raw files, trades or bar series.
- Euro foreign exchange reference rates: Source: ECB statistics. Not published on the site yet.

Systokardia is not affiliated with, endorsed by or sponsored by Binance or the European Central Bank.

## Scope and safety

Research tool. Not investment or medical advice. No order execution. Public or synthetic data only; synthetic data never appears on the public site.
