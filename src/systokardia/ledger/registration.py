"""Hypothesis families and pre-registration records. See ADR 0006 sections 1, 3, 4 and 6."""

from __future__ import annotations

import itertools
import json
import math
from collections.abc import Iterator
from datetime import date
from pathlib import Path
from typing import Annotated, Any, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    StringConstraints,
    ValidationError,
    model_validator,
)

from systokardia.core.errors import ConfigError
from systokardia.core.hashing import canonical_json, config_hash

#: Family id rule from ADR 0006 section 1: lowercase letters, digits and hyphens, 1 to 40 long.
FAMILY_PATTERN = r"^[a-z0-9-]{1,40}$"
#: Families with this prefix hold known-answer checks and are never registered.
KNOWN_ANSWER_PREFIX = "ka-"
#: Registration id rule from ADR 0006 section 3: ``reg-YYYYMMDD-NN``.
REGISTRATION_ID_PATTERN = r"^reg-[0-9]{8}-[0-9]{2}$"

FamilyId = Annotated[str, StringConstraints(pattern=FAMILY_PATTERN)]
RegistrationId = Annotated[str, StringConstraints(pattern=REGISTRATION_ID_PATTERN)]
Text = Annotated[str, StringConstraints(min_length=1, pattern=r"\S")]
HypothesisId = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,39}$")]
ParameterName = Annotated[str, StringConstraints(pattern=r"^[a-z_][a-z0-9_]{0,63}$")]
Sha256Hex = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
GridValue = bool | int | FiniteFloat | str
Direction = Literal["greater", "less", "two-sided"]
MultipleTesting = Literal["holm", "benjamini-hochberg", "none"]
FamilyStatus = Literal["unreported", "reported"]

_STRICT = ConfigDict(strict=True, frozen=True, extra="forbid")


def _require_unique(values: tuple[Any, ...], what: str) -> None:
    # Canonical JSON keeps 1, 1.0 and true apart, which Python equality does not.
    if len({canonical_json(v) for v in values}) != len(values):
        raise ValueError(f"{what} must be unique")


class Hypothesis(BaseModel):
    """A falsifiable statement with a primary metric, a direction and its baselines."""

    model_config = _STRICT

    id: HypothesisId
    statement: Text
    primary_metric: Text
    direction: Direction
    baselines: tuple[Text, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique_baselines(self) -> Self:
        _require_unique(self.baselines, "baselines")
        return self


class Grid(BaseModel):
    """Every parameter with the full list of values to be tested."""

    model_config = _STRICT

    parameters: dict[ParameterName, tuple[GridValue, ...]] = Field(min_length=1)

    @model_validator(mode="after")
    def _non_empty_unique_values(self) -> Self:
        for name, values in self.parameters.items():
            if not values:
                raise ValueError(f"parameter {name!r} needs at least one value")
            _require_unique(values, f"values of parameter {name!r}")
        return self

    @property
    def max_trials(self) -> int:
        """Number of configurations in the grid: the product of the value counts."""
        return math.prod(len(values) for values in self.parameters.values())

    def problem_with(self, config: Any) -> str | None:
        """Return why ``config`` is not one configuration of this grid, or ``None`` if it is.

        Values are compared by canonical JSON, so ``256`` and ``256.0`` are different values.
        """
        data = json.loads(canonical_json(config))
        if not isinstance(data, dict):
            return "configuration must be an object"
        missing = sorted(set(self.parameters) - set(data))
        if missing:
            return f"configuration is missing parameters: {', '.join(missing)}"
        extra = sorted(set(data) - set(self.parameters))
        if extra:
            return f"configuration has parameters outside the grid: {', '.join(extra)}"
        for name in sorted(self.parameters):
            allowed = {canonical_json(v) for v in self.parameters[name]}
            value = canonical_json(data[name])
            if value not in allowed:
                return f"{name}={value} is not in the grid"
        return None

    def configurations(self) -> Iterator[dict[str, GridValue]]:
        """Yield every configuration, parameters in name order, values in the stated order."""
        names = sorted(self.parameters)
        for combo in itertools.product(*(self.parameters[name] for name in names)):
            yield dict(zip(names, combo, strict=True))


class Period(BaseModel):
    """A date range, start inclusive and end exclusive."""

    model_config = _STRICT

    start: date
    end: date

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.start >= self.end:
            raise ValueError("start must be before end")
        return self


class DataScope(BaseModel):
    """Which data the registration covers, split into calibration and evaluation segments."""

    model_config = _STRICT

    provider: Text
    symbol: Text
    calibration: Period
    evaluation: Period
    manifest_hash: Sha256Hex

    @model_validator(mode="after")
    def _calibration_first(self) -> Self:
        if self.calibration.end > self.evaluation.start:
            raise ValueError("the calibration period must end on or before the evaluation start")
        return self


class Analysis(BaseModel):
    """Validation scheme, significance level, correction method and the null-result rule."""

    model_config = _STRICT

    split: Text
    alpha: float = Field(gt=0, lt=1)
    multiple_testing: MultipleTesting
    null_rule: Text


class RegistrationInput(BaseModel):
    """A registration file as written by the owner. The ledger assigns the id and the time.

    ``max_trials`` may be stated in the file; it is checked against the grid and never stored
    as given, because the ledger always derives it from the grid.
    """

    model_config = _STRICT

    family: FamilyId
    title: Text
    supersedes: RegistrationId | None = None
    hypotheses: tuple[Hypothesis, ...] = Field(min_length=1)
    grid: Grid
    data_scope: DataScope
    analysis: Analysis
    max_trials: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.family.startswith(KNOWN_ANSWER_PREFIX):
            raise ValueError(
                f"families starting with {KNOWN_ANSWER_PREFIX} are reserved for known-answer checks"
            )
        _require_unique(tuple(h.id for h in self.hypotheses), "hypothesis ids")
        derived = self.grid.max_trials
        if self.max_trials is not None and self.max_trials != derived:
            raise ValueError(f"max_trials {self.max_trials} does not match the grid size {derived}")
        return self

    def content(self) -> dict[str, Any]:
        """Return the registered content as JSON data: every field except ``max_trials``."""
        return self.model_dump(mode="json", exclude={"max_trials"})

    def content_hash(self) -> str:
        """Return the SHA-256 of the canonical JSON of ``content()``."""
        return config_hash(self.content())


class Registration(BaseModel):
    """One immutable pre-registration record as stored in the ledger."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    registration_id: RegistrationId
    family: FamilyId
    title: str
    created_at: str
    supersedes: RegistrationId | None
    hypotheses: tuple[Hypothesis, ...]
    grid: Grid
    data_scope: DataScope
    analysis: Analysis
    max_trials: int
    content_hash: str
    #: Derived, not stored: true when the family's evaluation segment was read before this
    #: registration was recorded (ADR 0006 section 6).
    post_hoc: bool
    prev_hash: str
    record_hash: str


class Family(BaseModel):
    """One immutable family record. Families are never deleted."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    family_id: FamilyId
    created_at: str
    prev_hash: str
    record_hash: str


class FamilySummary(BaseModel):
    """What ``ledger ls --families`` shows for one family."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    family_id: FamilyId
    created_at: str
    registrations: int
    latest_registration: str
    trials: int
    confirmatory_trials: int
    evaluation_passes: int
    status: FamilyStatus


def load_registration(path: Path | str) -> RegistrationInput:
    """Read and validate a registration file (JSON).

    Raises:
        ConfigError: if the file cannot be read or is not a valid registration.
    """
    try:
        raw = Path(path).read_bytes()
    except OSError as exc:
        raise ConfigError(f"cannot read {path}: {exc.strerror or exc}") from exc
    try:
        return RegistrationInput.model_validate_json(raw)
    except ValidationError as exc:
        details = "; ".join(
            f"{'.'.join(str(p) for p in err['loc']) or 'file'}: {err['msg']}"
            for err in exc.errors()
        )
        raise ConfigError(f"{path} is not a valid registration: {details}") from exc
