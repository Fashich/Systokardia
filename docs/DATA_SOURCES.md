# Data Sources

This register lists every external dataset or data provider Systokardia plans to use. A source is added to the codebase only after its license and terms of use are checked and recorded here.

Raw third-party data is never committed to this repository. Local caches live in the gitignored `data/` folder.

| Domain | Source | Intended use | Terms and license | Verified on |
|---|---|---|---|---|
| Markets | Binance Vision spot aggTrades, monthly files (entry below) | Bars, ECG metrics, tail risk | Binance Vision Dataset Terms 1.0; CC BY-NC-SA 4.0; non-commercial only (ADR 0004) | 2026-12-07 |
| Markets | Public macro and rate series | Risk-free rate, context variables | To verify | Not yet |
| Cardiac signal | PhysioNet open-access ECG databases | Verify the HRV implementation (FR-E6) | To verify | Not yet |
| Cardiovascular outcomes | Public-use survey data with linked mortality follow-up | Survival analysis (Phase 2) | To verify | Not yet |
| Cardiovascular classification | UCI heart disease datasets | Classification baseline only | To verify | Not yet |
| Insurance portfolio | Synthetic generator in this repository | Claims simulation (Phase 2) | Not applicable | Not applicable |

## Binance Vision spot aggTrades

Read the terms in ADR 0004 before using this source. Not legal advice.

| Field | Value |
|---|---|
| Provider | Binance Vision (`binance-vision` in paths and in the ledger) |
| Base URL | `https://data.binance.vision/` |
| Dataset type | Spot aggregate trades, monthly files: `data/spot/monthly/aggTrades/<SYMBOL>/<SYMBOL>-aggTrades-<yyyy-mm>.zip` |
| Terms | Binance Vision Dataset Terms, version 1.0 |
| Terms date | 2026-08-26 (last updated, as stated in the document) |
| Terms PDF SHA-256 | `0ec62cd26207f8be17f424d83240f671280ec4b17f7ef9a0026e7b6e0258121f` (144891 bytes, as supplied by the owner; the PDF is not committed) |
| Date read | 2026-12-07 |
| License | CC BY-NC-SA 4.0, non-commercial use only |
| Redistribution | Never. Raw files, Parquet caches and per-trade or per-bar series are not committed or published; only manifests (file names plus SHA-256) and aggregate results are |
| Attribution | Data-derived reports and figures name Binance Vision as the source and carry CC BY-NC-SA 4.0; no logos, no implied endorsement |
| Checksum method | SHA-256 of each zip, compared with the `.CHECKSUM` file published beside it (`sha256sum` format) before the file is placed in the cache |
| Fetching | `systokardia data fetch --provider binance-vision --symbol <S> --month <yyyy-mm>`: sequential, at most one request per second, backoff on errors and on HTTP 429 with `Retry-After` honoured, stop on HTTP 418, descriptive User-Agent, each file fetched once |
| File format | One CSV per zip, eight columns: aggregate trade id, price, quantity, first trade id, last trade id, timestamp, buyer was maker, best price match. A header row is accepted when present; the files checked so far (BNBBTC 2024-06 and 2025-06, see ADR 0007) had none. Timestamps are in milliseconds before 2025 and in microseconds from 2025-01-01 (binance-public-data README); the unit is detected per file |

Known limit, accepted for P1-04: `data fetch` reads a month in batches, but then holds the whole month in memory to normalize it, compute the content hash and write the Parquet file. A month of a heavily traded pair can need several GB of RAM. Fetch small pairs first and watch memory. Hashing and writing in chunks is a follow-up, to be decided after the memory of a real fetch is measured.

## Checklist before adding a source

1. Read the provider terms of use, including rules on automated access and redistribution.
2. Record the license, the citation text, and the access date in the table above.
3. Add a provider adapter behind the data interface so the source can be swapped without changing core code.
4. Add the dataset content hash to the ledger on first load.
