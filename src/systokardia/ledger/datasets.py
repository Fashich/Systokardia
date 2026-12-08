"""Dataset records: what was cached, from which sources, under which hashes (ADR 0007)."""

from __future__ import annotations

from typing import Annotated, Any

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, StringConstraints

from systokardia.core.names import NAME_PATTERN, PERIOD_PATTERN

Sha256 = Annotated[str, StringConstraints(pattern=r"^[0-9a-fA-F]{64}$"), AfterValidator(str.lower)]
Name = Annotated[str, StringConstraints(pattern=NAME_PATTERN)]
SourceName = Annotated[str, StringConstraints(min_length=1, max_length=255)]


class DatasetInput(BaseModel):
    """What the caller states about a cached dataset. The ledger adds id, time and hashes.

    ``content_hash`` is the dataset's identity; ``file_hash`` only detects a damaged cache file.
    ``provenance`` holds what the provider states about the source: terms version and date,
    access date, source URLs and how the file was read (ADR 0004). It is empty for tables that
    did not come from a provider.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    provider: Name
    symbol: Name
    dataset: Name
    period: Annotated[str, StringConstraints(pattern=PERIOD_PATTERN)]
    source_hashes: dict[SourceName, Sha256] = Field(default_factory=dict)
    file_hash: Sha256
    content_hash: Sha256
    row_count: int = Field(ge=0)
    table_schema: dict[str, Any]
    normalization_version: int = Field(ge=1)
    report: dict[str, Any]
    provenance: dict[str, Any] = Field(default_factory=dict)


class DatasetRecord(DatasetInput):
    """A dataset record as stored in the ledger."""

    dataset_id: str
    created_at: str
    prev_hash: str
    record_hash: str
