# ADR 0007: Storage for data, ledger and results

- Status: Proposed
- Date: 2026-12-07

Blocks P1-03. Related: PRD FR-D1, FR-D2, FR-L1, FR-L5, ADR 0001 (ledger storage), ADR 0004 (provider terms) and ADR 0006 (ledger records).

## Context

PRD names Parquet plus DuckDB for market data and "DuckDB or SQLite" for the ledger. The foundation already ships a SQLite ledger with UPDATE and DELETE triggers and a SHA-256 hash chain. The open questions are which store holds what, how a dataset gets a hash that survives library upgrades, and how files are laid out so a reviewer can re-run a case study from a manifest.

## Decision

### 1. Two stores with different jobs
- **Ledger: SQLite, kept.** Small, transactional, one writer, in the standard library, and it already enforces append-only through triggers. As far as I know DuckDB has no trigger support, so moving the ledger there would lose that enforcement. Verify this at P1-03.
- **Data: Parquet files, queried through DuckDB.** Columnar, compressed, immutable once written. DuckDB runs in-process, opens Parquet read-only and holds no persistent database file. That avoids a second source of truth.
- Polars does transforms (bars, rolling features); Arrow is the interchange format between Polars, DuckDB and the Parquet writer.

### 2. Layout (under a configurable home, default from the platform data directory)
```
<home>/
  ledger.sqlite
  raw/        downloaded source files exactly as received (zip, checksum files)
  parquet/    <provider>/<symbol>/<dataset>/<yyyy-mm>.parquet
  results/    run outputs (JSON, figures), addressed by run id
```
`raw/`, `parquet/` and the home folder stay outside git. Writes go to a temp file and are moved into place atomically, so a crash never leaves a half file.

### 3. Hashes (what the ledger stores)
Three levels, because file bytes can change with library versions while the data does not:
1. **Source hash**: SHA-256 of each downloaded file, verified against the provider's checksum file (ADR 0004). Recorded in the dataset manifest.
2. **File hash**: SHA-256 of the Parquet file bytes. Detects corruption of the cache.
3. **Content hash**: SHA-256 over a canonical serialization of the normalized table: fixed column order, rows sorted by a documented key, each column as name, dtype and little-endian values, strings as length-prefixed UTF-8. It does not depend on the Parquet writer or compression. **The ledger and ADR 0006 trial identity use the content hash.**

A dataset is registered in the ledger as an append-only `dataset` record (provider, symbol, period, source hashes, file hash, content hash, row count, schema, normalization version). A test builds the same table through two code paths and checks equal content hashes.

### 4. Normalization rules (fixed, versioned)
- Timestamps become int64 microseconds since epoch in UTC. The source unit is detected and recorded. As far as I recall Binance spot files changed their timestamp unit during 2025, so the loader must check the unit per file instead of assuming it, and a test covers both. Verify against the provider documentation when P1-04 is written.
- Prices and quantities are stored as float64 as delivered. Aggregate trade ids are kept as int64 so rows keep the provider's order. Empty source columns are kept and flagged (the UI already shows a warning for an empty `is_buyer_maker`).
- Duplicates, gaps and out-of-order rows are reported, not repaired silently. The normalization report goes into the dataset record.

### 5. Results and exports
Run outputs are canonical JSON files plus figures, addressed by run id and referenced from the ledger by hash. The static export for the public site (ADR 0009) reads only these result files, never the Parquet data.

### 6. Concurrency and safety
One ledger writer at a time (SQLite file lock plus an explicit lock file for long runs). Parquet files are never modified. DuckDB connections are read-only. The ledger path and data home are validated, and the API (ADR 0008) never accepts file paths from clients.

### 7. Dependencies
`pyarrow`, `polars`, `duckdb` are pinned through the lockfile and covered by the dependency audit. They sit in the core install, since the data layer is core. Only the interface groups are optional (ADR 0008).

## Alternatives considered

- **Ledger inside DuckDB.** Rejected: no trigger enforcement, the same single-writer constraint as SQLite without the benefits, and it ties the audit trail to a faster-moving file format.
- **Everything in SQLite, including trades.** Rejected: slow for analytical scans of millions of rows.
- **Polars lazy scans only, no DuckDB.** Possible and lighter. Kept DuckDB because it gives a SQL interface for `data query`, ad-hoc checks and the reviewer experience, at the cost of one more dependency. Reconsider if the dependency proves heavy against the install-time goal.
- **Hash only the Parquet bytes.** Rejected: Parquet output can differ between writer versions for identical data.
- **Postgres or ClickHouse.** Rejected: not local-first, heavy for a single-user research tool.

## Consequences

- Reproducibility survives upgrades of pyarrow or compression settings, because identity is the content hash.
- A reviewer re-runs a case study from the manifest: download source files, verify source hashes, rebuild Parquet, compare the content hash, run.
- The content-hash function becomes a contract with its own known-answer tests and changes only with a version bump of the normalization version.
- Disk use is bounded by narrow case-study scopes (one symbol, a few months); the home path is configurable so large caches can live on another drive.

## Open points

1. DuckDB in core despite the extra dependency, or Polars only until a query need appears.
2. Content hash over the normalized table (as above) as the ledger identity.
3. Default data home on Windows: per-user data directory, not inside the repo.
