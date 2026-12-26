"""Records written to and read from the ledger."""

from __future__ import annotations

from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, model_validator

from systokardia.ledger.registration import (
    KNOWN_ANSWER_PREFIX,
    FamilyId,
    RegistrationId,
    Sha256Hex,
    Text,
)

Status = Literal["exploratory", "registered"]
Metric = float | int | str | bool | None
RunKind = Literal[
    "exploration", "confirmatory", "abandoned", "selftest", "verify", "known_answer", "report"
]
Segment = Literal["calibration", "evaluation"]

#: Run kinds that count as trials of their family (ADR 0006 section 2).
COUNTED_RUN_KINDS: frozenset[str] = frozenset({"exploration", "confirmatory", "abandoned"})
#: Run kinds that are recorded but never count as trials.
UNCOUNTED_RUN_KINDS: frozenset[str] = frozenset({"selftest", "verify", "known_answer", "report"})
#: Run kinds that may name a registration and read the evaluation segment.
REGISTERED_RUN_KINDS: frozenset[str] = frozenset({"confirmatory", "abandoned", "verify"})
#: Record layout version written by this code. Version 1 records predate run kinds.
RECORD_VERSION = 2


class RunInput(BaseModel):
    """What a caller supplies to record a run. The ledger derives everything else.

    ``kind`` names the computation (for example ``ecg``); ``run_kind`` names its role in the
    research process and decides whether the run counts as a trial.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    kind: str = Field(min_length=1)
    run_kind: RunKind
    config: Any
    seed: int = Field(ge=0)
    data_hash: str | None = None
    family: FamilyId | None = None
    registration_id: RegistrationId | None = None
    segment: Segment | None = None
    manifest_hash: Sha256Hex | None = None
    reason: Text | None = None
    statistic: FiniteFloat | None = None
    returns_hash: Sha256Hex | None = None
    result: Any
    metrics: dict[str, Metric] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        kind = self.run_kind
        if (kind == "abandoned") != (self.reason is not None):
            raise ValueError("a reason is required for abandoned runs and only for them")
        known_answer_family = (self.family or "").startswith(KNOWN_ANSWER_PREFIX)
        if (kind == "known_answer" and not known_answer_family) or (
            known_answer_family and kind not in ("known_answer", "verify")
        ):
            raise ValueError(
                f"known_answer runs belong to {KNOWN_ANSWER_PREFIX}* families, which hold only "
                "known_answer runs and their verify runs"
            )
        if self.registration_id is not None and kind not in REGISTERED_RUN_KINDS:
            raise ValueError(f"run kind {kind} cannot name a registration")
        if kind == "confirmatory" and (
            self.registration_id is None or self.segment != "evaluation"
        ):
            raise ValueError("confirmatory runs need a registration and the evaluation segment")
        if self.segment == "evaluation":
            if self.registration_id is None:
                raise ValueError("reading the evaluation segment needs a registration")
            if self.manifest_hash is None:
                raise ValueError("reading the evaluation segment needs the manifest hash")
        return self


class RunRecord(BaseModel):
    """One immutable ledger record.

    Records with ``record_version`` 1 were written before run kinds existed. For them the ledger
    reports ``family`` from the old ``hypothesis`` field, ``run_kind`` as ``selftest`` or
    ``exploration``, and ``counted`` and ``trial_index`` by the old rule; nothing is rewritten.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    run_id: str
    record_version: int
    kind: str
    run_kind: RunKind
    created_at: str
    config_hash: str
    config_json: str
    data_hash: str | None
    seed: int
    family: str | None
    registration_id: str | None
    segment: Segment | None
    manifest_hash: str | None
    reason: str | None
    statistic: float | None
    returns_hash: str | None
    hypothesis: str | None
    status: Status
    counted: bool
    trial_index: int | None
    trials: int
    code_version: str
    result_hash: str
    metrics: dict[str, Metric]
    prev_hash: str
    record_hash: str
