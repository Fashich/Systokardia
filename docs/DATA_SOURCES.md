# Data Sources

This register lists every external dataset or data provider Systokardia plans to use. A source is added to the codebase only after its license and terms of use are checked and recorded here.

Raw third-party data is never committed to this repository. Local caches live in the gitignored `data/` folder.

| Domain | Source | Intended use | Terms and license | Verified on |
|---|---|---|---|---|
| Markets | Binance Vision spot aggTrades, monthly files (entry below) | Bars, ECG metrics, tail risk | Binance Vision Dataset Terms 1.0; CC BY-NC-SA 4.0; non-commercial only (ADR 0004) | 2026-12-07 |
| Markets | ECB euro foreign exchange reference rates, daily (entry below) | Risk toolkit on daily returns, public raw series | ECB reuse policy: free reuse with "Source: ECB statistics", unmodified, third-party data excluded (ADR 0009) | API docs 2026-12-09; series check 2026-12-12 |
| Markets | Public macro and rate series | Risk-free rate, context variables | To verify | Not yet |
| Cardiac signal | PhysioNet open-access ECG databases | Verify the HRV implementation (FR-E6) | To verify | Not yet |
| Cardiovascular outcomes | Public-use survey data with linked mortality follow-up | Survival analysis (Phase 2) | To verify | Not yet |
| Cardiovascular classification | UCI heart disease datasets | Classification baseline only | To verify | Not yet |
| Test data | Synthetic generators in this repository (`data synthetic`) | Known-answer tests of estimators and detectors; never published (ADR 0009 decision 6) | Not applicable | Not applicable |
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

## ECB euro foreign exchange reference rates

Read ADR 0009 before using this source. Not legal advice.

| Field | Value |
|---|---|
| Provider | European Central Bank, ECB Data Portal (`ecb` in paths and in the ledger) |
| API | `https://data-api.ecb.europa.eu/service/data/<flow>/<series key>`, SDMX 2.1 RESTful (documentation at `https://data.ecb.europa.eu/help/api/overview`, read 2026-12-09) |
| Dataset type | Flow `EXR`, daily series such as `EXR.D.USD.EUR.SP00.A` (dimensions joined by dots: frequency, currency, denominator currency, rate type, series variation, as in the documentation's example). Only single daily `EXR` series are accepted so far |
| Request | One month per request: `startPeriod=<yyyy-mm>-01&endPeriod=<last day>&format=structurespecificdata&detail=full` (SDMX-ML 2.1 structure specific data, data plus attributes). HTTP 404 means no results |
| Terms page | `https://www.ecb.europa.eu/stats/ecb_statistics/governance_and_quality_framework/html/usage_policy.en.html` ("Policy regarding the reuse of ESCB statistics"); no version or date on the page, no copy hashed |
| Date read | 2026-12-09, partly verbatim and partly through a summary. TODO (owner): read the original page in full and confirm the points below |
| License position | Free reuse of published statistics if the source is quoted, irrespective of commercial or non-commercial use; statistics and their metadata must not be modified; third-party data is excluded without the originator's permission |
| Redistribution | Not addressed separately by the policy. Unmodified series may be published with the attribution (`publishable: series_with_attribution`); computed values are labeled "computed by Systokardia from ECB statistics" and kept apart from the series |
| Attribution | `Source: ECB statistics` |
| Checksum method | None published by the ECB. The SHA-256 of each response is computed on receipt and recorded as the source hash |
| Fetching | `systokardia data fetch --provider ecb --series EXR.D.USD.EUR.SP00.A --month <yyyy-mm>`: same polite fetcher as Binance Vision (sequential, at most one request per second, backoff, descriptive User-Agent), each month requested once and kept read-only in the raw cache |
| Stored table | `time_period` (the date as delivered, `yyyy-mm-dd`, no time of day invented), `obs_value` (the value text as delivered), `value` (its float64 reading, null for missing or non-numeric text such as `NaN`), `obs_attributes` (other observation attributes, verbatim, as canonical JSON). Series attributes are kept verbatim in the dataset record |
| Per-series reuse check | Every series must have `SOURCE_AGENCY` = `4F0`, or it is refused before it is cached. Checked on 2026-12-12 for `EXR.D.USD.EUR.SP00.A`: the API response with `detail=nodata` (fetched by the owner, not committed) carries `SOURCE_AGENCY="4F0"`, and the ECB Data Portal page of the same series (`https://data.ecb.europa.eu/data/datasets/EXR/EXR.D.USD.EUR.SP00.A`) shows its source as "ECB", with unit `99Q1=100`, collection A and four decimals as in the response. Outcome: passed. Any other source agency may be third-party data, which the reuse policy excludes. Not yet seen: observation-level attributes; they are kept verbatim, and the first full month fetched should be read before any series is published |
| Fixtures | `systokardia data fixture --series <key> --month <m> --out tests/fixtures/ecb` copies a fetched month verbatim with a `.sha256` file and a notice carrying the attribution. Run by the owner only |

## Checklist before adding a source

1. Read the provider terms of use, including rules on automated access and redistribution.
2. Record the license, the citation text, and the access date in the table above.
3. Add a provider adapter behind the data interface so the source can be swapped without changing core code.
4. Add the dataset content hash to the ledger on first load.
