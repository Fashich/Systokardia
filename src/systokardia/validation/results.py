"""Result types shared by the validation methods."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class NotComputable(BaseModel):
    """A method could not produce a value for this input; ``reason`` says why.

    Methods return this instead of a number when the input does not support one, for example a
    constant series or too few observations.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    reason: str
