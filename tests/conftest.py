"""Shared test helpers."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from systokardia.ledger import RegistrationInput

#: Synthetic registration file. Every value in it is a test value, not a research choice.
REGISTRATION_SAMPLE = Path(__file__).parent / "fixtures" / "registration_sample.json"

RegistrationData = dict[str, Any]
MakeRegistration = Callable[..., RegistrationInput]


def sample_registration_data() -> RegistrationData:
    """Return a fresh copy of the synthetic registration as plain JSON data."""
    data: RegistrationData = json.loads(REGISTRATION_SAMPLE.read_text(encoding="utf-8"))
    return data


@pytest.fixture
def registration_data() -> RegistrationData:
    return sample_registration_data()


@pytest.fixture
def make_registration() -> MakeRegistration:
    """Build a validated registration from the sample with top-level fields replaced."""

    def build(**overrides: Any) -> RegistrationInput:
        data = sample_registration_data()
        data.update(overrides)
        return RegistrationInput.model_validate_json(json.dumps(data))

    return build
