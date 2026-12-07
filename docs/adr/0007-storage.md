# ADR 0007: Storage for data, ledger and results

- Status: Accepted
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

## Clarifications from implementation

Recorded while building P1-03 (2026-12-07), so that this record and the code say the same thing. The owner accepted the three open points as proposed: DuckDB is in the core install, the content hash is the dataset identity, and the default data home is the per-user data directory, outside the repository. Nothing found during implementation argues against any of them.

- **DuckDB triggers (section 1).** Checked directly against DuckDB 2.0.1, the version in `uv.lock`: `CREATE TRIGGER` is rejected with a parser error, and the DuckDB documentation pages on SQL statements and PostgreSQL compatibility do not describe trigger support. The ledger stays in SQLite.
- **Read-only DuckDB.** Each query opens a new in-memory database, so no DuckDB file exists. The Parquet files are registered as Arrow datasets, then `enable_external_access` is switched off and `lock_configuration` is switched on. After that, a query cannot read other files, write files (`COPY ... TO`), attach databases or load extensions, and cannot switch access back on. On top of that sandbox, `query_parquet` accepts exactly one `SELECT` statement.
- **Dataset records in the chain.** Ledger schema version 4 adds the `datasets` table with UPDATE and DELETE triggers. The `chain` table had a CHECK constraint listing the record types, and SQLite cannot change a CHECK constraint in place. The migration therefore rebuilds `chain` in the way the SQLite documentation describes: create the new table, copy every row verbatim (positions and hashes included), drop the old table, rename, and recreate the triggers, all in the one migration transaction. `DROP TABLE` does not fire the DELETE trigger. No record is rewritten, the copied chain verifies as before, and a test checks that a migrated ledger has the same schema as a fresh one.
- **Content hash format.** The byte format is documented in `systokardia.data.canonical` and pinned by known-answer tests (exact bytes and digest). Rows are sorted by the schema's sort key, then by every other column, so the hash does not depend on input row order; rows out of order are visible in the normalization report instead. Sort key columns must be `timestamp_us`, `int64` or `string` and not nullable. Nulls are encoded with one validity byte per row. Every NaN is written as `0x7FF8000000000000`; `0.0` and `-0.0` stay distinct. The normalization version is part of the hashed bytes.
- **Normalization (section 4).** Integer inputs are widened to int64 only when the cast is exact; float32 is widened to float64; anything else of the wrong type is refused rather than converted. Datetime columns must be UTC. `timestamps_to_us` converts seconds, milliseconds, microseconds and nanoseconds exactly and refuses sub-microsecond values and overflow, so the P1-04 loader only has to detect the unit. The report counts repeated sort keys, rows out of order, gaps in the id column, nulls per nullable column and empty columns, and is stored in the dataset record.
- **Writes (sections 2 and 6).** A file is written to a temporary name in its target folder, flushed, read back and compared with the content hash, and then placed with a hard link, which fails if the target exists. Where hard links are not available, an existence check and an atomic rename are used, relying on the single writer. Placed files are made read-only. A file is written before its ledger record, so a failed recording leaves a file that `data ls` shows as `no record`.
- **Data home.** Resolved from `--home`, then `SYSTOKARDIA_HOME`, then `%LOCALAPPDATA%\Systokardia` on Windows, `~/Library/Application Support/Systokardia` on macOS, or `$XDG_DATA_HOME/Systokardia` (default `~/.local/share/Systokardia`) elsewhere. A home that is a file or lies inside a git work tree is refused. Provider, symbol and dataset names allow only letters, digits, `_` and `-`, and periods must be `yyyy-mm`, so no name can leave its folder.
- **Repeated records.** The ledger accepts more than one dataset record for the same provider, symbol, dataset and period, since it is append-only. `data ls` compares each file with the latest record and shows `ok`, `file changed`, `file missing` or `no record`.
- **Deferred.** The CLI still defaults to `.systokardia/ledger.sqlite3` for the ledger; moving that default to `<home>/ledger.sqlite` changes where existing ledgers are looked for, so it is left for a separate change. Downloads and checksum files are P1-04; `verify_source` and `parse_checksum` (the `sha256sum` line format) are ready for it.

Decided by the owner on 2026-12-08 (issue #33), replacing the note on repeated records above. A dataset record equal to an earlier one in every stated field (provider, symbol, dataset, period, source hashes, file hash, content hash, row count, schema, normalization version and report) is not appended again; the ledger returns the earlier record, so rebuilding an identical file after it was lost adds nothing to the chain. A record that differs in any field is appended, including a new content hash for the same provider, symbol, dataset and period: the ledger keeps the history instead of refusing it. `data ls` compares each file with the latest record for its key, counts the records before it, and marks the row `changed (N earlier)` when any earlier record has another content hash. A new file hash with the same content hash is not a content change.

Decided by the owner on 2026-12-08 (issue #35), replacing the deferred note on the ledger default above and the default path named in ADR 0001. Every CLI command now uses `<home>/ledger.sqlite` unless `--ledger` or `SYSTOKARDIA_LEDGER` names another file; commands that use the ledger accept `--home`. While the data home has no ledger yet and the old `.systokardia/ledger.sqlite3` exists in the working directory, the CLI keeps using the old file and prints a warning that names `systokardia ledger copy`. That command copies, never moves: it reads the source read-only through SQLite's backup API, upgrades and verifies the hash chain of the copy only, and places the copy without replacing an existing file. The old file stays in place and unchanged; removing it is left to the owner.
