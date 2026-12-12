"""Tests for the pre-registration models (ADR 0006 sections 1 and 3)."""

from __future__ import annotations

import itertools
import json
import math
import string
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from conftest import REGISTRATION_SAMPLE, MakeRegistration, RegistrationData
from systokardia.core import ConfigError, canonical_json, config_hash
from systokardia.ledger import Grid, Hypothesis, RegistrationInput, load_registration

# Strategies -----------------------------------------------------------------------------------

GRID_VALUES = st.one_of(
    st.booleans(),
    st.integers(min_value=-(10**6), max_value=10**6),
    st.floats(allow_nan=False, allow_infinity=False),
    st.text(max_size=6),
)
PARAM_NAMES = st.from_regex(r"[a-z][a-z0-9_]{0,7}", fullmatch=True)
GRIDS = st.builds(
    Grid,
    parameters=st.dictionaries(
        PARAM_NAMES,
        st.lists(GRID_VALUES, min_size=1, max_size=4, unique_by=canonical_json).map(tuple),
        min_size=1,
        max_size=4,
    ),
)
TEXT = st.text(
    alphabet=string.ascii_letters + string.digits + " .,-é", min_size=1, max_size=20
).filter(str.strip)
#: Characters of a family slug; any non-empty string of them up to 40 long is a valid id.
FAMILY_CHARS = string.ascii_lowercase + string.digits + "-"
HYPOTHESES = st.builds(
    Hypothesis,
    id=st.builds(
        str.__add__,
        st.sampled_from(string.ascii_letters + string.digits),
        st.text(alphabet=string.ascii_letters + string.digits + "_-", max_size=9),
    ),
    statement=TEXT,
    primary_metric=TEXT,
    direction=st.sampled_from(["greater", "less", "two-sided"]),
    baselines=st.lists(TEXT, min_size=1, max_size=3, unique=True).map(tuple),
)


@st.composite
def registrations(draw: st.DrawFn) -> RegistrationInput:
    days = sorted(
        draw(
            st.lists(
                st.dates(min_value=date(2000, 1, 1), max_value=date(2030, 12, 31)),
                min_size=4,
                max_size=4,
                unique=True,
            )
        )
    )
    grid = draw(GRIDS)
    return RegistrationInput(
        family=draw(st.text(alphabet=FAMILY_CHARS, min_size=1, max_size=40)),
        title=draw(TEXT),
        supersedes=draw(
            st.none()
            | st.builds(
                "reg-{:08d}-{:02d}".format,
                st.integers(min_value=0, max_value=99_999_999),
                st.integers(min_value=0, max_value=99),
            )
        ),
        hypotheses=tuple(
            draw(st.lists(HYPOTHESES, min_size=1, max_size=3, unique_by=lambda h: h.id))
        ),
        grid=grid,
        data_scope={
            "provider": draw(TEXT),
            "symbol": draw(TEXT),
            "calibration": {"start": days[0], "end": days[1]},
            "evaluation": {"start": days[2], "end": days[3]},
            "manifest_hash": f"{draw(st.integers(min_value=0, max_value=2**256 - 1)):064x}",
        },
        analysis={
            "split": draw(TEXT),
            "alpha": draw(st.floats(min_value=0, max_value=1, exclude_min=True, exclude_max=True)),
            "multiple_testing": draw(st.sampled_from(["holm", "benjamini-hochberg", "none"])),
            "null_rule": draw(TEXT),
        },
        max_trials=draw(st.sampled_from([None, grid.max_trials])),
    )


def validate(data: dict[str, Any]) -> RegistrationInput:
    return RegistrationInput.model_validate_json(json.dumps(data))


# Known answers --------------------------------------------------------------------------------


def test_sample_file_loads(make_registration: MakeRegistration) -> None:
    registration = load_registration(REGISTRATION_SAMPLE)
    assert registration == make_registration()
    assert registration.family == "test-family"
    assert registration.grid.max_trials == 6
    assert registration.data_scope.calibration.start == date(2024, 1, 1)
    assert registration.hypotheses[0].baselines == ("naive",)


def test_grid_size_known_answer() -> None:
    grid = Grid(parameters={"a": (1, 2, 3), "b": ("x", "y"), "c": (True,)})
    assert grid.max_trials == 6
    assert list(grid.configurations())[:2] == [
        {"a": 1, "b": "x", "c": True},
        {"a": 1, "b": "y", "c": True},
    ]


def test_content_excludes_the_stated_max_trials(make_registration: MakeRegistration) -> None:
    stated = make_registration(max_trials=6)
    unstated = make_registration()
    assert stated.content() == unstated.content()
    assert "max_trials" not in stated.content()
    assert stated.content_hash() == config_hash(unstated.content())


@pytest.mark.parametrize(
    "family",
    ["h1-duration-variability", "h2-regularity-breaks", "a", "0", "x" * 40],
)
def test_family_slug_accepts(make_registration: MakeRegistration, family: str) -> None:
    assert make_registration(family=family).family == family


@pytest.mark.parametrize("family", ["", "H1", "h1_duration", "h1 duration", "x" * 41, "hé", "h1\n"])
def test_family_slug_rejects(registration_data: RegistrationData, family: str) -> None:
    registration_data["family"] = family
    with pytest.raises(ValidationError, match="family"):
        validate(registration_data)


@pytest.mark.parametrize("family", ["ka-", "ka-hashing", "ka-h1"])
def test_known_answer_families_cannot_be_registered(
    registration_data: RegistrationData, family: str
) -> None:
    registration_data["family"] = family
    with pytest.raises(ValidationError, match="reserved for known-answer checks"):
        validate(registration_data)


def test_stated_max_trials_must_match_the_grid(registration_data: RegistrationData) -> None:
    registration_data["max_trials"] = 6
    assert validate(registration_data).max_trials == 6
    registration_data["max_trials"] = 5
    with pytest.raises(ValidationError, match="max_trials 5 does not match the grid size 6"):
        validate(registration_data)


@pytest.mark.parametrize(
    "parameters",
    [
        {},
        {"window": []},
        {"window": [128, 128]},
        {"window": ["a", "a"]},
        {"Window": [1]},
        {"1window": [1]},
        {"window": [[1]]},
        {"window": [None]},
    ],
)
def test_bad_grids_are_rejected(
    registration_data: RegistrationData, parameters: dict[str, Any]
) -> None:
    registration_data["grid"] = {"parameters": parameters}
    with pytest.raises(ValidationError):
        validate(registration_data)


def test_grid_keeps_distinct_types_distinct() -> None:
    grid = Grid(parameters={"x": (1, 1.0, True, "1")})
    assert grid.max_trials == 4
    assert [type(v) for v in grid.parameters["x"]] == [int, float, bool, str]


def test_grid_rejects_non_finite_floats() -> None:
    with pytest.raises(ValidationError):
        Grid(parameters={"x": (math.nan,)})
    with pytest.raises(ValidationError):
        Grid(parameters={"x": (math.inf,)})


def test_hypothesis_ids_must_be_unique(registration_data: RegistrationData) -> None:
    registration_data["hypotheses"] = registration_data["hypotheses"] * 2
    with pytest.raises(ValidationError, match="hypothesis ids must be unique"):
        validate(registration_data)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("baselines", []),
        ("baselines", ["naive", "naive"]),
        ("direction", "up"),
        ("statement", "   "),
        ("statement", ""),
        ("id", "has space"),
        ("primary_metric", 1),
    ],
)
def test_bad_hypotheses_are_rejected(
    registration_data: RegistrationData, field: str, value: object
) -> None:
    registration_data["hypotheses"][0][field] = value
    with pytest.raises(ValidationError):
        validate(registration_data)


def test_at_least_one_hypothesis(registration_data: RegistrationData) -> None:
    registration_data["hypotheses"] = []
    with pytest.raises(ValidationError):
        validate(registration_data)


@pytest.mark.parametrize(
    ("calibration", "evaluation", "message"),
    [
        (("2024-07-01", "2024-01-01"), ("2024-07-01", "2025-01-01"), "start must be before end"),
        (("2024-01-01", "2024-01-01"), ("2024-07-01", "2025-01-01"), "start must be before end"),
        (("2024-01-01", "2024-08-01"), ("2024-07-01", "2025-01-01"), "calibration period"),
        (("2024-07-01", "2025-01-01"), ("2024-01-01", "2024-07-01"), "calibration period"),
    ],
)
def test_periods_are_checked(
    registration_data: RegistrationData,
    calibration: tuple[str, str],
    evaluation: tuple[str, str],
    message: str,
) -> None:
    scope = registration_data["data_scope"]
    scope["calibration"] = dict(zip(("start", "end"), calibration, strict=True))
    scope["evaluation"] = dict(zip(("start", "end"), evaluation, strict=True))
    with pytest.raises(ValidationError, match=message):
        validate(registration_data)


@pytest.mark.parametrize(
    ("section", "field", "value"),
    [
        ("analysis", "alpha", 0),
        ("analysis", "alpha", 1),
        ("analysis", "alpha", 1.5),
        ("analysis", "alpha", "0.05"),
        ("analysis", "multiple_testing", "bonferroni"),
        ("analysis", "null_rule", ""),
        ("data_scope", "manifest_hash", "AB" * 32),
        ("data_scope", "manifest_hash", "ab" * 31),
        ("data_scope", "symbol", 5),
    ],
)
def test_bad_scope_and_analysis_are_rejected(
    registration_data: RegistrationData, section: str, field: str, value: object
) -> None:
    registration_data[section][field] = value
    with pytest.raises(ValidationError):
        validate(registration_data)


@pytest.mark.parametrize("supersedes", ["reg-2026120-01", "r-20261207-0001", "reg-20261207-1"])
def test_supersedes_must_look_like_a_registration_id(
    registration_data: RegistrationData, supersedes: str
) -> None:
    registration_data["supersedes"] = supersedes
    with pytest.raises(ValidationError, match="supersedes"):
        validate(registration_data)


def test_unknown_fields_are_rejected(registration_data: RegistrationData) -> None:
    registration_data["grid"]["max_trials"] = 6
    with pytest.raises(ValidationError, match="max_trials"):
        validate(registration_data)


def test_models_are_frozen(make_registration: MakeRegistration) -> None:
    registration = make_registration()
    with pytest.raises(ValidationError):
        registration.title = "changed"


def test_load_registration_reports_a_missing_file(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="cannot read"):
        load_registration(tmp_path / "missing.json")


def test_load_registration_reports_invalid_json(tmp_path: Path) -> None:
    path = tmp_path / "broken.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(ConfigError, match="is not a valid registration"):
        load_registration(path)


def test_load_registration_names_the_bad_field(
    tmp_path: Path, registration_data: RegistrationData
) -> None:
    registration_data["family"] = "Bad Family"
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(registration_data), encoding="utf-8")
    with pytest.raises(ConfigError, match="family"):
        load_registration(path)


# Properties -----------------------------------------------------------------------------------


@given(GRIDS)
def test_grid_size_is_the_product_of_value_counts(grid: Grid) -> None:
    configs = list(grid.configurations())
    expected = math.prod(len(values) for values in grid.parameters.values())
    assert grid.max_trials == expected == len(configs)
    assert len({canonical_json(c) for c in configs}) == len(configs)
    product = itertools.product(*(grid.parameters[name] for name in sorted(grid.parameters)))
    assert [canonical_json(list(c.values())) for c in configs] == [
        canonical_json(list(p)) for p in product
    ]


# registrations() builds and validates a whole registration per example. Under coverage that
# is slow enough to trip Hypothesis' too_slow health check, which only measures generation
# speed; the number of examples and every assertion stay as they are.
@settings(suppress_health_check=[HealthCheck.too_slow])
@given(registrations())
def test_canonical_json_round_trip(registration: RegistrationInput) -> None:
    text = canonical_json(registration)
    again = RegistrationInput.model_validate_json(text)
    assert again == registration
    assert canonical_json(again) == text
    assert again.content_hash() == registration.content_hash()


# registrations() builds and validates a whole registration per example. Under coverage that
# is slow enough to trip Hypothesis' too_slow health check, which only measures generation
# speed; the number of examples and every assertion stay as they are.
@settings(suppress_health_check=[HealthCheck.too_slow])
@given(registrations())
def test_content_hash_ignores_key_order(registration: RegistrationInput) -> None:
    data = json.loads(canonical_json(registration))
    shuffled = json.dumps(dict(reversed(list(data.items()))))
    assert RegistrationInput.model_validate_json(shuffled).content_hash() == (
        registration.content_hash()
    )
