# ADR 0009: Public demo and deployment

- Status: Proposed
- Date: 2026-12-07

Owner choices recorded: Cloudflare Pages; no request to Binance; use other real data instead; the public site shows real data only, with no seed, sample or fabricated data. Amends ADR 0004 point 2 and ADR 0008 points 2 and 3. Local mode stays; a public static mode is added.

## Context

The owner wants a public, free, convincing result, no dependence on Binance permission, and nothing on the public site that is invented. Constraints:
- Binance Vision terms (ADR 0004): non-commercial only (3.4); anything derived, including charts and models, is covered (2.4); no hosting of the datasets or derivative real-time or historical data feeds (4.3); redistributed derivative work needs attribution and CC BY-NC-SA 4.0 (4.5); no signals, bots, paid newsletters or commercial products (4.2, 4.4); no implied endorsement (8.2).
- ECB statistics usage policy (read 2026-12-07, through a summary): free reuse of published statistics, commercial or not; the source must be quoted ("Source: ECB statistics"); statistics and their metadata must not be modified; third-party data is excluded without the originator's permission; redistribution is not addressed separately.
- FRED (legal page and API terms, read 2026-12-07): forbids storing, caching, archiving, mirroring or incorporating its content into another database, and forbids use for AI or ML training; some series are third-party copyright. Rejected as a published source. The legal page was truncated in the reading, so read the original clause before using FRED for anything else.
- A public service with live compute would let visitors trigger runs (ledger trial counts, abuse, cost) and push toward "hosting".
- The return on this project is credibility and hiring signal. Direct profit from Binance-derived output would breach 3.4, 4.2 and 4.4.
- Publishing figures and aggregates derived from Binance data is already allowed under 4.5 with attribution and CC BY-NC-SA 4.0, so no consent request is needed.

## Decision

1. **Public site is static, no backend, on Cloudflare Pages (free plan).** The free plan has unlimited bandwidth, 500 builds a month, up to 20,000 files per site and 25 MiB per file. Check at setup whether Cloudflare now points new static sites to its Workers static-assets product; both are free and the bundle is the same, only the deploy command differs.
2. **Deploy from GitHub Actions, not from Cloudflare's own build.** The bundle needs a Python step (`export-static`), so CI builds it and publishes with Cloudflare's direct-upload command. The owner creates the Cloudflare API token and account id and stores them as GitHub repository secrets himself; no token is ever pasted into chat, files or logs. The workflow runs on release tags, pins actions by version, and uses least-privilege token scope (Pages edit on one project).
3. **Same UI, two data adapters.** The web UI talks to a client interface with an HTTP implementation (local API, ADR 0008) and a static implementation (JSON files from an export).
4. **`export-static` writes a deterministic bundle**: result JSON, run records, a manifest of hashes, the terms and attribution notice. A test exports twice and compares bytes.
5. **Real data only on the public site.** No synthetic series, no seed data, no placeholder charts. Three sources, each with its own publication rule:
   - **Tier E, ECB statistics, interactive.** Daily euro foreign exchange reference rates (series family `EXR`, key shape `EXR.D.<CCY>.EUR.SP00.A`, to verify at implementation) feed the risk toolkit: VaR, Expected Shortfall, EVT, Kupiec and Christoffersen backtests all work on daily returns. Raw series are shown unmodified with metadata and "Source: ECB statistics". Returns, VaR and other metrics are labeled "computed by Systokardia from ECB statistics" and never presented as ECB output. Each series is checked for third-party content before its loader is written, and the result goes in `docs/DATA_SOURCES.md`.
   - **Tier R, Binance Vision, run locally: figures and aggregate tables only**, with attribution, CC BY-NC-SA 4.0, the research-only disclaimer and the no-affiliation line. No per-bar series, no downloadable series, no raw trades. A visitor can read any JSON the page loads, so a zoomable series is a downloadable series; that is why only figures and aggregates go public.
   - **Tier C, on-chain DEX swaps, interactive, pending a spike.** Real swap events have irregular timing that fits the interval idea. It goes public only if the spike shows usable data and the access path's terms allow it.
6. **Synthetic data stays out of the public site.** The generator (P1-06) exists for tests and for the known-answer suite (a validator cannot be checked without inputs whose truth is known). Its output is never shown as data. Whether simulation summaries, such as a detector false-positive rate table from the known-answer suite, may appear as labeled validation evidence is an open point; the default is no.
7. **Test fixtures come from real data where possible.** Small verbatim slices of ECB series, with checksums and attribution, replace invented fixtures in CI. Binance raw data is never committed (ADR 0004), so tests that need it are marked local-only and skipped in CI. Hand-derived known-answer cases stay as unit-test inputs and are never displayed.
8. **Signature feature: in-browser ledger verification.** The site ships published run records with their hash chain; the browser recomputes SHA-256 over canonical JSON with WebCrypto and shows pass or fail. Python and JS must canonicalize byte for byte the same, so shared test vectors in both languages are mandatory. Published records are real: data-ingestion records (source checksum, file hash, content hash) from real downloads first, analysis runs as they exist.
9. **No live compute, no accounts, no user data collected, no third-party trackers.** The Run button is a copy-ready command.
10. **README as front door**: live link, 60-second walkthrough, each case study's headline including null results, and a short "what this does and does not show".
11. **No monetization from Binance-derived output.** A commercial angle needs a written license from Binance (3.4) or another source with commercial terms, decided in a new ADR.

## Open real-data options (checked 2026-12-07)

| Source | What was found | Fit |
|---|---|---|
| ECB statistics | Free reuse with attribution, unmodified statistics, third-party data excluded | Chosen for Tier E. Series-level check pending. |
| FRED | No storing, caching, mirroring or AI training; third-party series | Rejected for publication. |
| On-chain DEX swap events | Swaps arrive at irregular times and are market data. The chain has no vendor license; the access path does (own node: none; RPC providers and indexers: their own terms). | Tier C candidate. Needs a feasibility spike (one week of swaps from the most active ETH/stablecoin pool: events per day, gaps, usable intervals) and its own definition as an amendment to ADR 0005. |
| Google BigQuery blockchain datasets | Community-managed Ethereum and Bitcoin tables; storage free, queries billed | Convenient access path for the spike; terms of reuse of query results not verified. |
| Paradigm Data Portal | Three CC0 datasets: contract deployments, native transfers, contract slots | Open, but not market trades. |
| FI-2010 limit order book benchmark | Real data, reported CC BY 4.0, but pre-processed, normalized and labeled | Unsuitable: raw event times are gone. |
| Tardis.dev free samples, Kraken downloads | No redistribution terms found | Do not publish. |
| Datasets relabeled CC BY that come from Binance | Binance terms still apply | Not relied on. |

## Roadmap changes

| # | Item | Branch | Depends on |
|---|---|---|---|
| P1-38 | `export-static` command and bundle manifest (ingestion records first, results later) | `feat/export-static` | P1-07 |
| P1-39 | Cloudflare Pages deploy workflow (tag-triggered, secrets by owner) | `ci/pages-deploy` | P1-38 |
| P1-40 | Landing README, walkthrough, in-browser ledger verification | `docs/landing-readme` | P1-39 |
| P1-41 | Static data adapter for the web UI | `feat/web-static-adapter` | P1-34, P1-38 |
| P1-42 | ECB loader (SDMX), per-series terms check, real fixture slices | `feat/data-ecb` | P1-03 |

Scope notes: P1-06 stays, but as a test and validation tool only. A research spike `spike/onchain-swaps` (no merge, notes only) decides Tier C. The performance spike in ADR 0008 uses real Binance bars run locally (never published) instead of a synthetic 100k-bar series.

First public release is v0.1 with P1-38 to P1-40 and P1-42: a landing page that verifies the real ingestion ledger in the browser and shows the raw ECB series. Interactive risk views on ECB data arrive once P1-28 to P1-30 and P1-41 are in. The interval (ECG) module is public as figures from Binance data until Tier C exists.

## Alternatives considered

- **Synthetic interactive tier (earlier draft).** Rejected by the owner: the portfolio must not show invented data.
- **GitHub Pages.** Free for public repositories with soft limits (about 100 GB a month, 1 GB site); the owner chose Cloudflare. Same static bundle, so switching later is a deploy-step change.
- **Hugging Face Spaces.** Static Spaces are free; Spaces that run compute need a paid plan per current docs and free hardware sleeps after about 48 hours. Not chosen.
- **Live backend on a free tier.** Sleeps, adds attack surface and a path to "hosting". Rejected.
- **Asking Binance for written consent.** Possible later, not part of the plan.
- **Local only.** Safe but invisible to a reviewer. Rejected by the owner.

## Consequences

- A reviewer opens a URL, interacts with real ECB series and the risk toolkit, reads real-data case-study results from Binance as figures, and verifies the audit trail with no install.
- Everything shown is real. The cost: no interactive view of real tick data unless Tier C succeeds, and the early public site is thinner (v0.1 is a verification and data page, not a full dashboard).
- ECB's "no modification" rule shapes the UI: raw series and computed metrics are visibly separate.
- Two data adapters, an export step and a deploy workflow add maintenance; the byte-identical export test and pinned actions keep them honest.
- Cross-language canonical JSON becomes a tested contract.

## Open points

1. Simulation summaries from the known-answer suite on the public site: allowed as labeled validation evidence, or never. Default: never.
2. Provenance of the 619-bar sample in the design handoff: if it is not a real series, it stays a design placeholder and is never shipped.
3. Tier C go or no-go after the spike.

## Clarifications from implementation

- **ECB API (P1-42).** Verified in the ECB Data Portal API documentation on 2026-12-09: entry point `https://data-api.ecb.europa.eu/service/`, query `data/EXR/D.USD.EUR.SP00.A`, so the key shape `EXR.D.<CCY>.EUR.SP00.A` holds with `EXR` as the flow. The loader requests one month at a time as SDMX-ML 2.1 structure specific data with attributes.
- **Dates (P1-42).** Daily reference rates are stored with their date as delivered (`time_period`, `yyyy-mm-dd`) and no timestamp, because the ECB publishes no time of day for them.
- **Publication policy (P1-42).** Provider terms carry `publishable`: `aggregates` for Binance Vision, `series_with_attribution` for the ECB, `none` otherwise. The static export (P1-38) enforces it.
- **Per-series check (P1-42).** The check is fail-closed: a series is cached only if its `SOURCE_AGENCY` is `4F0`, which the ECB Data Portal shows as "ECB" for `EXR.D.USD.EUR.SP00.A` (checked 2026-12-12, see `docs/DATA_SOURCES.md`). Any other source agency is refused as possible third-party data.
- **Synthetic marking (P1-06).** A synthetic dataset has provider `synthetic`, a name starting `synthetic-` and `synthetic = true` in its ledger record; the ledger refuses any record where these disagree. Bars built from synthetic trades inherit the marking. `data synthetic` prints a warning that the output is for tests and known-answer checks only. `data.publication.check_exportable` refuses synthetic datasets; P1-38 calls it before writing anything.
- **Static bundle (P1-38).** Owner decisions of 2026-12-12: (1) record files hold the canonical JSON exactly as hashed, and a browser verifier keeps each number's text as written instead of re-formatting it, because JavaScript cannot tell `1` from `1.0` or write `1e-05` the way Python does; the shared vectors state this contract. (2) A synthetic dataset anywhere in the ledger stops the whole export with a message naming it; synthetic data belongs in a separate data home (`docs/DEPLOY.md`). (3) Known-answer runs also stop the export (open point 1 stays "never"); `selftest` and `verify` runs may be published. Records holding local paths or user or machine names stop the export too; the owner decides how to proceed if that ever happens. The audit of the current ledger on 2026-12-12 found none.
- **Deploy (P1-39).** Owner decisions of 2026-12-19: (1) the bundle is exported on the owner's machine and committed in `site/bundle/`, because CI has no ledger; the workflow verifies it with `verify-static` before deploying. (2) Cloudflare Pages stays the target. Cloudflare's documentation, read 2026-12-19, says new static sites should start with Workers; Pages is still supported, the free limits are the same (20,000 files, 25 MiB per file) and `_headers` works on both, so a later move only changes the deploy step. The token needs Account, Cloudflare Pages, Edit; the documentation read shows it scoped to the account, with no way to limit it to one project as decision 2 asked. Actions are pinned by commit SHA; wrangler is pinned to 4.176.0.
- **Public page (P1-40).** Owner decisions of 2026-12-20: (1) the app shell from the design handoff (rail, top bar with the equivalent CLI command and a Copy button, run strip), with only the screens that exist in the rail: Overview and Verify; Data joins once a separate item exports unmodified ECB series. (2) Verification runs when the Verify screen opens, with a Run again button, and shows each record's checks and its dataset provenance. (3) The run strip shows bundle facts (schema, bundle hash, ledger tip, as of, record count, verification status), since no analysis run exists yet; the Run button is left out. (4) Every value on the page is read from the bundle; a missing bundle or failed check is shown as such, never replaced by sample values. Fixtures live only in tests. The theme choice is kept in the browser's local storage and sent nowhere. The page text states that a pass shows the published ledger is internally consistent and unchanged since publication, and does not prove the computations were run honestly.
