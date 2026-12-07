# ADR 0002: Run identity, hashing, and seeded randomness

- Status: Accepted
- Date: 2026-12-07

## Context

The same data, configuration, seed, and code version must give identical result hashes. That needs one definition of how things are hashed, how a run is named, and where randomness comes from.

## Decision

Run id. `r-YYYYMMDD-NNNN`, where the date is the UTC creation date and `NNNN` is a per-day sequence starting at `0001`, assigned by the ledger inside the append transaction.

Canonical JSON. Configuration and results are serialized with sorted keys, compact separators `(",", ":")`, ASCII escaping, and NaN and infinity rejected. Pydantic models are dumped in JSON mode first. Integers and floats are distinct: `1` and `1.0` hash differently, so typed models are used for configuration.

Hashes. SHA-256 everywhere. The configuration hash is taken over the canonical JSON. The data hash is taken over the raw bytes of the input file, read in 1 MiB chunks. The ledger stores the full 64-character hex digest. An 8-character prefix is used only for display in the CLI and the UI, never for comparison.

Seeded randomness. A run owns one integer seed. Code obtains a `numpy.random.Generator` by name from the run, for example `bootstrap` or `simulation`. Each name maps to its own stream through `numpy.random.SeedSequence`, with the spawn key derived from a hash of the name, so a stream does not change when another stream is added or reordered. No module reads the global `random` or legacy `numpy.random` state, and a test enforces this by scanning the source.

Trial count. The trial count of a hypothesis family is the number of counted runs recorded under the same hypothesis, plus this run. Runs without a registered hypothesis form their own family. Self-test runs are recorded but not counted.

## Alternatives considered

- Hash prefixes as identifiers. Too short to be collision-safe over a long history.
- Python `hash()` or `pickle` for hashing. Not stable across processes and versions.
- One shared generator split by call order. A new draw anywhere would change every later result.

## Consequences

- Reproducibility rests on one small module whose behavior is covered by property-based tests.
- Changing the canonical form changes every configuration hash. It would need a new ADR and a version marker in the record.
