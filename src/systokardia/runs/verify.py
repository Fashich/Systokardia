"""Verification of a recorded run by re-execution (FR-L3, ADR 0006 section 2).

The hash chain is checked first. Then the run is computed again from its stored config, seed and
datasets, and the result hash and every metric are compared with the record. The ledger keeps
only the hash of a result, so a result that differs is reported by its two hashes. A completed
re-execution is recorded as a ``verify`` run, which never counts as a trial.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any, Literal

from systokardia.core.errors import DataError
from systokardia.core.hashing import canonical_json, config_hash, file_hash, short_hash
from systokardia.data.home import DataHome
from systokardia.ledger import Ledger, RunInput, RunRecord, current_code_version
from systokardia.runs.registry import DEFAULT_RUNNERS, LocalDataset, RunContext, RunnerRegistry

Outcome = Literal["pass", "fail", "not_re_executable", "chain_broken"]


@dataclass(frozen=True)
class Difference:
    """One field that differs. A metric missing on one side is shown as None there."""

    field: str
    recorded: Any
    recomputed: Any


@dataclass(frozen=True)
class VerifyReport:
    """The outcome of ``ledger verify`` for one run."""

    run_id: str
    kind: str
    outcome: Outcome
    chain_problems: tuple[str, ...] = ()
    differences: tuple[Difference, ...] = ()
    warnings: tuple[str, ...] = ()
    recomputed_result_hash: str | None = None
    verify_run_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready form."""
        data = asdict(self)
        data["chain_problems"] = list(self.chain_problems)
        data["warnings"] = list(self.warnings)
        data["differences"] = [asdict(d) for d in self.differences]
        return data


def _code_warning(recorded: str, current: str) -> tuple[str, ...]:
    if recorded == current:
        return ()
    text = f"the run was recorded with code version {recorded}; the current tree is {current}"
    if recorded.endswith(".dirty") or current.endswith(".dirty"):
        text += " (.dirty means uncommitted changes)"
    return (text,)


def _local_datasets(ledger: Ledger, record: RunRecord, home: DataHome) -> tuple[LocalDataset, ...]:
    """The cached dataset the run read, checked against its file hash.

    Raises:
        DataError: if no dataset record has the run's data hash, or its file is missing or
            damaged. The message names the manifest hash and the files needed.
    """
    if record.data_hash is None:
        return ()
    manifest = record.manifest_hash or "none recorded"
    matches = [d for d in ledger.list_datasets() if d.content_hash == record.data_hash]
    if not matches:
        raise DataError(
            f"run {record.run_id} read data with content hash {record.data_hash}, and no dataset "
            f"record in this ledger has it; manifest hash: {manifest}"
        )
    needed: list[str] = []
    for dataset in matches:
        path = home.parquet_path(dataset.provider, dataset.symbol, dataset.dataset, dataset.period)
        if path.is_file() and file_hash(path) == dataset.file_hash:
            return (LocalDataset(record=dataset, path=path),)
        sources = ", ".join(sorted(dataset.source_hashes)) or "none recorded"
        needed.append(f"{path} (sources: {sources})")
    raise DataError(
        f"run {record.run_id} needs dataset {short_hash(record.data_hash)}, which is missing or "
        f"damaged in the local cache. Files needed: {'; '.join(needed)}. manifest hash: "
        f"{manifest}. Fetch them again with 'systokardia data fetch', or check downloads with "
        "'systokardia data verify-manifest'."
    )


def _differences(record: RunRecord, result_hash: str, metrics: dict[str, Any]) -> list[Difference]:
    found: list[Difference] = []
    if result_hash != record.result_hash:
        found.append(Difference("result_hash", record.result_hash, result_hash))
    recomputed: dict[str, Any] = json.loads(canonical_json(metrics))
    for name in sorted(set(record.metrics) | set(recomputed)):
        old = record.metrics.get(name)
        new = recomputed.get(name)
        same = (name in record.metrics) == (name in recomputed) and canonical_json(
            old
        ) == canonical_json(new)
        if not same:
            found.append(Difference(f"metrics.{name}", old, new))
    return found


def verify_run(
    ledger: Ledger,
    run_id: str,
    *,
    home: DataHome,
    registry: RunnerRegistry = DEFAULT_RUNNERS,
    record: bool = True,
    code_version: str | None = None,
    now: datetime | None = None,
) -> VerifyReport:
    """Verify the hash chain, then re-execute run ``run_id`` and compare it with its record.

    A run kind without a registered runner is reported as not re-executable, never as a pass.
    Nothing is recorded when the chain is broken or the run cannot be re-executed.

    Raises:
        LedgerError: if there is no such run.
        DataError: if a dataset the run read is not in the local cache.
        ConfigError: if the runner refuses the stored config or seed.
    """
    original = ledger.get(run_id)
    problems = ledger.verify_chain()
    if problems:
        return VerifyReport(run_id, original.kind, "chain_broken", chain_problems=tuple(problems))
    entry = registry.get(original.kind)
    if entry is None:
        return VerifyReport(run_id, original.kind, "not_re_executable")
    runner, reads_data = entry
    current = code_version if code_version is not None else current_code_version()
    warnings = _code_warning(original.code_version, current)
    datasets = _local_datasets(ledger, original, home) if reads_data else ()
    config = json.loads(original.config_json)
    output = runner(RunContext(config=config, seed=original.seed, datasets=datasets))
    result_hash = config_hash(output.result)
    differences = _differences(original, result_hash, output.metrics)
    outcome: Outcome = "fail" if differences else "pass"
    verify_id: str | None = None
    if record:
        verify_id = ledger.append(
            RunInput(
                kind=original.kind,
                run_kind="verify",
                config=config,
                seed=original.seed,
                data_hash=original.data_hash,
                family=original.family,
                registration_id=original.registration_id,
                segment=original.segment,
                manifest_hash=original.manifest_hash,
                result=output.result,
                metrics={
                    "verified_run": run_id,
                    "outcome": outcome,
                    "differences": len(differences),
                },
            ),
            now=now,
            code_version=current,
        ).run_id
    return VerifyReport(
        run_id,
        original.kind,
        outcome,
        differences=tuple(differences),
        warnings=warnings,
        recomputed_result_hash=result_hash,
        verify_run_id=verify_id,
    )
