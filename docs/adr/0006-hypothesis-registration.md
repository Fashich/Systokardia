# ADR 0006: Hypothesis registration and trial counting

- Status: Proposed
- Date: 2026-12-07

Blocks P1-01 and P1-12. Builds on ADR 0005 (interval definition) and PRD FR-L2, FR-L4, FR-V3, FR-V6, section 7.2 and 7.3.

## Context

The Deflated Sharpe Ratio, PBO and multiple-testing correction are only as honest as the trial count they read. The ledger already counts runs per family and excludes `selftest` runs, but "what is a trial", "what is a family" and "when does a hypothesis count as pre-registered" are not defined. Without definitions, a researcher (the owner included) can explore freely, then register the winner. This ADR fixes the rules and says which of them the software enforces and which it only records.

## Decision

### 1. Vocabulary
- **Hypothesis**: a falsifiable statement with a named primary metric, a direction, a baseline and a data scope.
- **Family**: the set of hypotheses and configurations that answer one research question. Its id is a slug (`[a-z0-9-]`, up to 40 characters). Planned families: `h1-duration-variability` and `h2-regularity-breaks`, matching the case-study branches.
- **Configuration**: one fully specified parameter set plus variant (for example log-interval or raw-seconds from ADR 0005, window length, step, z threshold, bars per day).
- **Trial**: one evaluated configuration of one family on one data segment. Identity is the triple (family, config hash, data content hash).

### 2. What counts
- Counted: runs of kind `exploration`, `confirmatory` and `abandoned` (a run stopped on purpose after seeing partial results, recorded with a reason).
- Not counted: `selftest`, `verify` (re-execution by `ledger verify`) and `known_answer` (synthetic checks, kept in their own `ka-*` families).
- Re-running the same triple does not add a trial. The ledger keeps the run record but the trial index does not move. P1-02 adapts the current counter if it counts every run.

### 3. Pre-registration record
Written before any confirmatory run, as an append-only ledger record of type `registration`, canonical JSON, hashed into the chain:
- `registration_id` (`reg-YYYYMMDD-NN`), `family`, `title`, `created_at`, `supersedes` (nullable).
- `hypotheses`: id, statement, primary metric, expected direction, baselines (realized volatility, GARCH family and naive per FR-V8).
- `grid`: every parameter with the full list of values to be tested; `max_trials` is derived from it.
- `data_scope`: provider, symbol, calibration period, evaluation period, and the manifest hash of the expected source files (ADR 0004).
- `analysis`: split and validation scheme, alpha, multiple-testing method, and the decision rule that defines a null result.

Values (grid, periods, alpha) are chosen by the owner at registration time. This ADR does not fix them.

### 4. Two segments, one look
- The **calibration segment** is open to exploration (kind `exploration`).
- The **evaluation segment** is read only by `confirmatory` runs that carry `--registration <id>`. The engine checks that the registration exists, that it predates the run, that the configuration is inside the registered grid and that the data scope matches. Otherwise it refuses.
- One registration allows one pass over its grid on the evaluation segment. A second pass needs a superseding registration, and the report states "evaluation segment reused" with the count.
- This is a guardrail, not a security boundary: a person who edits the code can bypass it. The ledger stores the git commit and a dirty-tree flag with each run, so a bypass is visible in the audit trail.

### 5. Counting for DSR, PBO and corrections
- DSR uses N = all counted trials in the family at the time of the evaluated run (exploration plus confirmatory plus abandoned). This is the conservative choice. Reports also show N for the confirmatory part alone.
- The ledger stores, for each trial, the summary statistic and a hash of its return series, so a later effective-N estimate (clustering correlated trials) is possible without re-running.
- Multiple testing: Benjamini-Hochberg inside a family for secondary results. The two primary tests (H1, H2) are corrected together with Holm when a release reports both. No other cross-family adjustment is applied, and the report says so.

### 6. Amendments and abandonment
- A change after registration is a new registration with `supersedes`. The old record stays. A change made after the evaluation segment was read is flagged `post_hoc`.
- Families are never deleted. A registered family with no report shows as `unreported` in `ledger ls --families`, so a null result cannot quietly disappear.

### 7. Reporting
Each report has a Registration section: id, date, grid size, trials run, trials abandoned, deviations, evaluation-segment reuse count, and a chip `pre-registered` or `exploratory` (the UI already reserves a neutral chip for exploratory). Null results get the same prominence as positive ones.

### 8. Public timestamp
Before the first confirmatory run, the registration JSON is committed under `docs/registrations/` and its hash is posted in a GitHub issue. The issue time is set by GitHub, which is stronger than a commit date the author controls. It is transparency, not independent proof, because the owner still runs the system.

### 9. Interfaces
- CLI: `systokardia hypothesis register <file>`, `hypothesis ls`, `hypothesis show <id>`, `ledger ls --families`; run commands take `--family` and `--registration`.
- Ledger changes (P1-01, P1-02): tables `families` and `registrations`; run records gain `family`, `registration_id`, `run_kind`, `config_hash`, `counted`, `trial_index`; a unique index on (family, config hash, data hash) for counted runs. Append-only triggers and the hash chain cover the new records.

## Alternatives considered

- **Honor system, no enforcement.** Rejected: leaves the exact gap this project exists to close.
- **One global trial counter.** Rejected: penalizes unrelated hypotheses and makes DSR meaningless for the second case study.
- **External registry (for example OSF) as the only record.** Not required. Mirroring the hash there is optional and cheap.
- **Count only confirmatory trials.** Rejected: exploration chooses what gets confirmed, so it belongs in N.

## Consequences

- Every case study starts with a registration file, so the grid is small and deliberate.
- The trial count in each report is traceable to ledger records, and DSR cannot be flattered by unlogged exploration.
- Extra ledger schema and two CLI commands to build and test (hypothesis-based tests: the guardrail refuses unregistered evaluation runs, dedupes identical triples, keeps `selftest` out of counts).

## Open points

1. Conservative N (all counted trials) for DSR, as above.
2. Holm across the two primary hypotheses, BH within families.
3. Public timestamp through a GitHub issue plus a committed registration file.

## Clarifications from implementation

Decided by the owner on 2026-12-07 while building P1-01 and P1-02, so that this record and the code say the same thing. A registration is flagged `post_hoc` automatically when any `confirmatory` or `abandoned` run of the same family read the evaluation segment before the registration was recorded; the ledger derives the flag from the hash-chain order instead of storing it. The `supersedes` chain of a family is linear: the first registration supersedes nothing, every later registration must supersede the latest one of its family, and branching is refused. Families starting with `ka-` are reserved for `known_answer` runs: `hypothesis register` refuses them, a `known_answer` run must use a `ka-` family, and a `ka-` family holds only `known_answer` runs and the `verify` runs that re-execute them (owner decision 2026-12-12, P1-07).

Implementation notes for section 4, recorded here so the guardrail is not read differently later:

- `confirmatory` and `abandoned` runs must name the latest registration of their family. `verify` runs may name a superseded one and never count.
- A configuration is inside the grid when its keys are exactly the grid parameters and each value equals a listed value by canonical JSON, so `256` and `256.0` differ. A fixed setting is listed as a parameter with one value.
- The data scope matches when the run's manifest hash equals the registration's `manifest_hash`.
- One pass: a registration accepts each configuration once across `confirmatory` and `abandoned` runs. Reading the same triple again under a superseding registration adds no trial and is shown as an extra evaluation pass.
- Runs recorded before ledger schema version 3 keep `record_version` 1 and are not rewritten. They are counted by the earlier rule (the `hypothesis` field as family, every run except `selftest`) and are not de-duplicated.
- `ledger verify` (P1-07) checks the whole hash chain first and re-executes nothing if it is broken. A run kind is re-executable only when a runner is registered for it (today: `selftest`); any other kind is reported as not re-executable, never as a pass. A completed re-execution, pass or fail, is recorded as a `verify` run with the original kind, config, seed, data hash, family, registration, segment and manifest hash, so it never moves a trial count. Nothing is recorded when the chain is broken, a dataset is missing, or no runner exists.
- Validation reports (P1-17) are recorded with run kind `report`, in the family of the evaluated run, and never count as trials. A family shows as `reported` once a valid report of one of its `confirmatory` runs is recorded, whatever the report found; a report whose known-answer tests failed or were not run does not change the status.
