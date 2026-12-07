# ADR 0004: Market data provider and terms of use

- Status: Accepted. Point 2 is extended by ADR 0009 (public static site that publishes aggregates and figures only).
- Date: 2026-12-07

Not legal advice. This record was written from the full terms text (the PDF supplied by the owner, read page by page), not from a summary. Terms can change; section 1.4 says amendments apply prospectively to datasets published after the change and do not touch data already downloaded under earlier terms.

## Context

The PRD (FR-D1, risk table) requires that provider terms are checked before any automated fetching, that raw third-party data is never committed, and that a source can be swapped without touching the core. The foundation loader reads Binance aggTrades CSV files. Binance publishes these as daily and monthly zip files on data.binance.vision, each with a `.CHECKSUM` file for SHA-256 verification.

## What the terms say (Binance Vision Dataset Terms, version 1.0, last updated 2026-08-26)

Reference copy: the PDF is not committed (it is Binance's document). `docs/DATA_SOURCES.md` records its URL, version, date read and SHA-256 `0ec62cd26207f8be17f424d83240f671280ec4b17f7ef9a0026e7b6e0258121f` (file size 144891 bytes, as supplied on 2026-12-07).

| Section | Text in short | Consequence here |
|---|---|---|
| 2.3 | Free access for any individual or legal entity, subject to these terms | Usable without an account |
| 2.4 | Anything derived from the datasets (charts, models, derivative indicators) is governed by these terms | Reports and figures are covered, not only raw files |
| 3.1, 3.2 | Licensed under CC BY-NC-SA 4.0; downloading, caching, querying or otherwise using the data binds you | The local cache is already "use" |
| 3.3 | Where both texts impose duties, the stricter applies; CC rights on data already downloaded are not limited | Follow the stricter reading everywhere |
| 3.4 | Commercial use excluded; needs a separate written enterprise license | Project stays non-commercial |
| 4.1 | Permitted: academic research, non-monetized open educational projects, algorithmic historical backtesting for purely personal non-production research, non-commercial open-source data science evaluations | Fits the research purpose |
| 4.2 | No live proprietary trading execution, automated commercial order generation, or signal distribution for compensation | Same as the PRD non-goal "no order execution" |
| 4.3 | No licensing, sub-licensing, selling, renting, leasing, hosting or commercially exploiting the datasets or derivative real-time or historical data feeds | No public hosting of data or data feeds, no API that serves data to others |
| 4.4 | No integration into commercial financial products, fund tools, paid newsletters, commercial trading bot platforms | Same |
| 4.5 | Redistributed derivative work needs attribution to Binance Vision and the identical CC BY-NC-SA 4.0 license | Drives the report license (option A below) |
| 5.2, 5.3 | Some metrics may carry third-party rights; Binance may modify or discontinue any pair, dataset or endpoint without notice | Use only price and trade files; re-check before using indicator files; do not depend on the archive staying online |
| 7.1, 7.2, 7.3 | Follow posted rate limits and download protocols; no scraping or continuous automated queries meant to get around limits or strain hosting; Binance may ban IPs or throttle | Polite, cached, sequential fetching |
| 8.2, 8.3 | May not represent or imply Binance sponsors, endorses or partners with your project, paper or software; may not use the name to market commercial applications | Factual attribution only; no logos; "Binance" never in the project name or tagline |
| 9.2 | No attempt to de-anonymize transaction identifiers | Aggregated trade ids stay opaque; no entity analysis |
| 6, 10, 11 | Research purposes only, no advice, as-is, liability limits, owner indemnifies Binance for misuse | Keep the PRD disclaimer visible; the indemnity is a reason to stay strictly inside 4.1 |
| 12 | Disputes follow the arbitration, governing law and class-waiver clauses of the Binance Terms of Use | Nothing to implement |

## Decision

1. **First provider: Binance Vision spot aggTrades**, monthly files, behind the provider interface (P1-04). The interface carries provider name, terms version and access date as dataset metadata, and these go into ledger provenance.
2. **No raw data in git and no public hosting of data.** `/data/` stays ignored. Test fixtures are hand-written or taken from sources whose terms allow it, and are labeled. The local web UI and API serve only to 127.0.0.1 and never to third parties (4.3). The public static site of ADR 0009 publishes figures and aggregate tables only, never per-bar series or raw trades.
3. **Polite fetching** (7.1, 7.2): monthly files, sequential, backoff on errors, SHA-256 check against the `.CHECKSUM` file, content-hash cache so a file is fetched once, descriptive User-Agent, no parallel bursts.
4. **Reproducibility without hosting.** The repo commits a manifest (file names plus SHA-256) for each case-study dataset. A reviewer downloads the same files and the manifest verifies them. Hashes are not data. The ledger already stores the dataset content hash.
5. **Reports: option A.** Code stays MIT. Case-study reports and figures that contain data-derived numbers live in their own directory under CC BY-NC-SA 4.0 with attribution to Binance Vision (2.4, 4.5). The README states the split in two lines. Option B (methods only, no numbers) is rejected because it removes the portfolio value.
6. **Non-commercial scope stated in the README**: research use only, no order execution, data from Binance Vision under its terms, no affiliation with or endorsement by Binance (8.2).
7. **Swap path.** Another provider implements the same interface and records its own terms in `docs/DATA_SOURCES.md`.

## Alternatives considered

- **Binance.US archive.** Its Terms of Use, as quoted by a third-party tracking site (not read at source), bar resale, distribution, public display and derivative use of the materials. Not used. Verify at source if it is ever reconsidered.
- **Public REST market-data endpoints (`data-api.binance.vision`).** Market-data-only, no API key; fine for small gap fills, not a bulk source. Optional later, same interface, same terms review.
- **Other exchange archives and macro series.** Not reviewed here. Each needs its own terms check first (see ADR 0009 for the ECB and FRED checks).

## Consequences

- A CC BY-NC-SA 4.0 notice and attribution appear wherever data-derived content is published.
- Case studies are tied to non-commercial use. Residual risk the owner accepts: "non-commercial" under CC is interpreted by purpose, and a public portfolio used in job applications is a gray area. The project earns nothing, sells nothing and offers no signals, which is the strongest position available short of asking Binance for written consent.
- If Binance changes or removes a dataset, past results remain auditable through stored hashes and the manifest lists exactly which files are needed to re-run them.
- Re-read the terms at each release and bump the recorded version and hash if they changed.

## Implementation notes for P1-04

- `docs/DATA_SOURCES.md` entry fields: provider, base URL, dataset type, terms version, terms date, terms PDF SHA-256, date read, license, redistribution rule ("never"), checksum method.
- Provider interface returns dataset metadata plus a lazy iterator of trades; file hashing happens on write (FR-D2).
- Network code lives only in the provider module; core and validation never import it, so tests run offline.
