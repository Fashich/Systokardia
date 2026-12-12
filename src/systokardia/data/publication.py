"""Publication guards: what may leave the machine in a public export (ADR 0009).

The static export (P1-38) asks these before it writes anything.
"""

from __future__ import annotations

from systokardia.core.errors import DataError
from systokardia.ledger import DatasetRecord
from systokardia.ledger.datasets import SYNTHETIC_PREFIX, SYNTHETIC_PROVIDER


def is_synthetic(record: DatasetRecord) -> bool:
    """Whether a dataset is generated test data, by its flag, provider or name."""
    return (
        record.synthetic
        or record.provider == SYNTHETIC_PROVIDER
        or record.dataset.startswith(SYNTHETIC_PREFIX)
    )


def check_exportable(record: DatasetRecord) -> None:
    """Refuse a dataset that must never appear in a public export.

    Raises:
        DataError: if the dataset is synthetic (ADR 0009 decision 6).
    """
    if is_synthetic(record):
        raise DataError(
            f"{record.provider}/{record.symbol}/{record.dataset} {record.period} "
            f"({record.dataset_id}) is synthetic; synthetic data is for tests and known-answer "
            "checks only and is never exported (ADR 0009 decision 6)"
        )
