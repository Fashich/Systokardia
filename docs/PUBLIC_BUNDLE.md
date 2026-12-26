# Public bundle

`systokardia export-static --out <dir>` writes the files the public site serves (ADR 0009). The directory must be new or empty; the export never overwrites files.

## Layout

| Path | Content |
|---|---|
| `manifest.json` | `schema_version`, `ledger_tip` (hash of the last record), `as_of` (time of the last record), `files` (path, SHA-256 and size of every other file, sorted by path) and `bundle_hash` (SHA-256 of the canonical JSON of the manifest without `bundle_hash`) |
| `ledger/chain.json` | `genesis_hash`, `tip_hash`, and per record in chain order: position, record type, record id, record hash and file name |
| `ledger/records/<pos>-<type>-<id>.json` | One ledger record: the canonical JSON that its `record_hash` covers, byte for byte, with no final newline |
| `datasets/<dataset id>.json` | Provenance of one dataset: provider, symbol, dataset, period, source hashes, file hash, content hash, row count, schema, normalization version, terms title and version, access time |
| `ATTRIBUTION.md` | Attribution for each provider whose data the ledger references |
| `NOTICE.md` | License split, what the hash chain does and does not prove, the research-only footer |

`results/` is reserved for result JSON. Runs record a result hash and metrics, not result files, so nothing is written there yet.

## Verifying

`systokardia verify-static <dir>` runs these checks on a bundle directory, and also refuses any file outside the layout above.

For each record in `ledger/chain.json`, in order: the SHA-256 of the record file equals `record_hash`, and the record's `prev_hash` equals the previous record's hash (the first equals `genesis_hash`). The last hash equals `tip_hash` and `manifest.json`'s `ledger_tip`. Every file listed in the manifest has the listed SHA-256.

Dataset, family and registration records name their type in `record_type`. Run records have no such field and are known by their `run_id`; a verifier that compares the type with `chain.json` must allow for that. `tests/vectors/bundle_every_type.json` is a test bundle with one record of each type.

A verifier that rebuilds the canonical text from the parsed record must follow the rules in ADR 0002 and pass `tests/vectors/canonical_json.json`. Numbers are already written the way Python writes them; keep each number's text unchanged. Keys sort by Unicode code point.

A passing check shows that the published records are internally consistent and unchanged since they were written. It does not prove that the computations were run honestly.

## Format rules

UTF-8 without BOM, in practice ASCII only. `\n` line endings. JSON files other than records end with one newline. Stable ordering. No clock time: every time comes from the ledger. Two exports of the same ledger are byte-identical.

## Never published

- Parquet tables, raw downloads, per-trade or per-bar series. Providers with `publishable = "aggregates"` (Binance Vision) contribute provenance and aggregate results only.
- Series values of any provider. Unmodified ECB series are allowed by their terms but not exported yet; the check fails closed.
- Synthetic datasets and known-answer runs. Any of them in the ledger stops the export.
- Data from a provider without a publication policy in `data.publication.PUBLIC_PROVIDERS`.
- Local paths, user names or machine names. A record holding one stops the export, because the record cannot be changed without breaking the chain.

## Limits

At most 25 MiB per file and 20,000 files, the Cloudflare Pages free plan limits. The export fails with a message if a limit is exceeded.
