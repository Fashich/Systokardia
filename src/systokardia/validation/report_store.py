"""Recording validation reports: a ``report`` run in the ledger and a JSON file in the results.

The file ``results/<run id>.json`` holds the canonical JSON of the report, so its SHA-256 is the
result hash of the ledger record.
"""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path

from pydantic import ValidationError

from systokardia.core.errors import DataError
from systokardia.core.files import place_new_file
from systokardia.core.hashing import sha256_hex
from systokardia.data.home import DataHome
from systokardia.ledger import Ledger, RunInput, RunRecord
from systokardia.ledger.models import Metric
from systokardia.validation.report import ValidationReport

REPORT_KIND = "validation-report"


def _path(home: DataHome, record: RunRecord) -> Path:
    return home.results_dir / f"{record.run_id}.json"


def record_report(
    ledger: Ledger, home: DataHome, report: ValidationReport, *, now: datetime | None = None
) -> RunRecord:
    """Append the report to the ledger and write its JSON to the results folder.

    The record belongs to the evaluated run's family and never counts as a trial. Its metrics
    hold the validity, every flag, and the version and hash of the thresholds.

    Raises:
        DataError: if the results file cannot be written.
    """
    metrics: dict[str, Metric] = {
        "evaluated_run": report.run.run_id,
        "evaluated_run_kind": report.run.run_kind,
        "overall": report.overall,
        "validity": report.validity,
        "thresholds_version": report.thresholds_version,
        "thresholds_hash": report.thresholds_hash,
    }
    metrics |= {f"section.{s.key}": s.status for s in report.sections}
    home.ensure()
    record = ledger.append(
        RunInput(
            kind=REPORT_KIND,
            run_kind="report",
            config=report.config,
            seed=report.config.seed,
            data_hash=report.run.data_hash,
            family=report.run.family,
            returns_hash=report.returns_hash,
            result=report,
            metrics=metrics,
        ),
        now=now,
    )
    target = _path(home, record)
    temp = target.with_name(f"{target.name}.{os.getpid()}.tmp")
    try:
        temp.write_bytes(report.canonical_json().encode("ascii"))
        place_new_file(temp, target)
    except OSError as exc:
        raise DataError(
            f"report {record.run_id} is in the ledger, but {target} was not written: {exc}"
        ) from exc
    finally:
        temp.unlink(missing_ok=True)
    return record


def load_report(ledger: Ledger, home: DataHome, run_id: str) -> ValidationReport:
    """Read a recorded report and check it against the ledger's result hash.

    Raises:
        LedgerError: if no run has this id.
        DataError: if the run is not a report, or its file is missing, changed or unreadable.
    """
    record = ledger.get(run_id)
    if record.run_kind != "report":
        raise DataError(f"run {run_id} is a {record.run_kind} run, not a validation report")
    path = _path(home, record)
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise DataError(f"cannot read report file {path}: {exc.strerror or exc}") from exc
    if sha256_hex(raw) != record.result_hash:
        raise DataError(f"{path} does not match the result hash in the ledger; it was changed")
    try:
        return ValidationReport.model_validate_json(raw)
    except ValidationError as exc:
        raise DataError(f"{path} is not a report this version can read: {exc}") from exc
