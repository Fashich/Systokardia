"""Records written to and read from the ledger."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

Status = Literal["exploratory", "registered"]
Metric = float | int | str | bool | None

#: Run kinds that are recorded but do not count as trials of any hypothesis family.
UNCOUNTED_KINDS: frozenset[str] = frozenset({"selftest"})


class RunInput(BaseModel):
    """What a caller supplies to record a run. The ledger derives everything else."""

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    kind: str = Field(min_length=1)
    config: Any
    seed: int = Field(ge=0)
    data_hash: str | None = None
    hypothesis: str | None = Field(default=None, min_length=1)
    result: Any
    metrics: dict[str, Metric] = Field(default_factory=dict)


class RunRecord(BaseModel):
    """One immutable ledger record."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    run_id: str
    kind: str
    created_at: str
    config_hash: str
    config_json: str
    data_hash: str | None
    seed: int
    hypothesis: str | None
    status: Status
    trials: int
    code_version: str
    result_hash: str
    metrics: dict[str, Metric]
    prev_hash: str
    record_hash: str
