# ADR 0001: Ledger storage

- Status: Accepted
- Date: 2026-12-07

## Context

The ledger is the reproducibility record of the project. Every run appends one record with its identity, inputs, seed, code version, and result hash, and the validation module reads the trial count from it. The architecture requires the ledger to be append-only by design. The store must work on Windows, Linux, and macOS without a server, must handle a second process appending at the same time, and must make tampering detectable.

## Decision

The ledger is a single SQLite file, by default `.systokardia/ledger.sqlite3`, accessed through the Python standard library.

- One table, `runs`, one row per run. The API exposes append and read operations only. There is no update or delete method.
- Database triggers abort any `UPDATE` or `DELETE` on `runs`, so a stray SQL statement cannot rewrite history.
- Each record stores `prev_hash` and `record_hash`. `record_hash` is the SHA-256 of the canonical JSON of the record including `prev_hash`, so the records form a hash chain. `ledger check` recomputes the chain and reports the first broken link.
- Appends run inside an immediate transaction, which also assigns the run id and the trial count, so two processes cannot receive the same id.

## Alternatives considered

- JSON Lines file. Simple to read, but concurrent appends and partial writes need extra care, and there is no built-in constraint to refuse edits.
- DuckDB. Good for analytics, but the file format is younger, a second writer is not supported, and the ledger does not need columnar scans. DuckDB stays in the stack for analytics over Parquet data, not for the ledger.
- A remote database. Contradicts the local-first design.

## Consequences

- No new dependency for the ledger.
- Triggers and the hash chain make tampering detectable, not impossible. Someone with write access to the file can drop the triggers, but they cannot repair the chain without recomputing every later hash, and a copy of any earlier `record_hash` exposes the change. The ledger is a tamper-evident record, not a security boundary.
- The schema is part of the public contract. A schema change needs a new ADR and a migration that appends, never rewrites.
