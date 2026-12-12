"""Tests for run kinds, trial counting and the evaluation guardrail (ADR 0006 sections 2, 4, 5)."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from conftest import MakeRegistration
from systokardia.core import GuardrailError, LedgerError
from systokardia.ledger import Ledger, Registration, RunInput

DAY0 = datetime(2026, 12, 6, 12, 0, 0, tzinfo=UTC)
DAY1 = datetime(2026, 12, 7, 9, 30, 5, tzinfo=UTC)
DAY2 = datetime(2026, 12, 8, 0, 0, 1, tzinfo=UTC)
MANIFEST = "ab" * 32
GRID_CONFIG = {"window": 256, "variant": "log-interval"}
EVAL_DATA = "e" * 64
CAL_DATA = "c" * 64


def run(**overrides: Any) -> RunInput:
    values: dict[str, Any] = {
        "kind": "ecg",
        "run_kind": "exploration",
        "config": {"window": 256},
        "seed": 7,
        "data_hash": CAL_DATA,
        "family": "test-family",
        "result": {"ok": True},
    }
    values.update(overrides)
    return RunInput(**values)


def confirm(registration: Registration, **overrides: Any) -> RunInput:
    values: dict[str, Any] = {
        "run_kind": "confirmatory",
        "config": GRID_CONFIG,
        "data_hash": EVAL_DATA,
        "registration_id": registration.registration_id,
        "segment": "evaluation",
        "manifest_hash": MANIFEST,
    }
    values.update(overrides)
    return run(**values)


@pytest.fixture
def ledger(tmp_path: Path) -> Iterator[Ledger]:
    with Ledger(tmp_path / "ledger.sqlite3") as handle:
        yield handle


@pytest.fixture
def registered(ledger: Ledger, make_registration: MakeRegistration) -> Registration:
    return ledger.register(make_registration(), now=DAY1)


# Run input rules ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"run_kind": "abandoned"}, "reason is required"),
        ({"reason": "stopped"}, "reason is required"),
        ({"run_kind": "known_answer"}, "known_answer runs"),
        ({"family": "ka-hashing"}, "known_answer runs"),
        ({"registration_id": "reg-20261207-01"}, "cannot name a registration"),
        ({"run_kind": "confirmatory"}, "confirmatory runs need"),
        (
            {"run_kind": "confirmatory", "registration_id": "reg-20261207-01"},
            "confirmatory runs need",
        ),
        (
            {"run_kind": "verify", "segment": "evaluation", "manifest_hash": MANIFEST},
            "needs a registration",
        ),
        (
            {"run_kind": "verify", "segment": "evaluation", "registration_id": "reg-20261207-01"},
            "needs the manifest hash",
        ),
        ({"run_kind": "trial"}, "run_kind"),
        ({"family": "Not A Slug"}, "family"),
        ({"statistic": float("nan")}, "statistic"),
        ({"returns_hash": "xyz"}, "returns_hash"),
    ],
)
def test_run_input_rules(overrides: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        run(**overrides)


def test_known_answer_runs_use_ka_families() -> None:
    assert run(run_kind="known_answer", family="ka-hashing").family == "ka-hashing"


def test_verify_runs_may_use_ka_families() -> None:
    assert run(run_kind="verify", family="ka-hashing").family == "ka-hashing"


# Counting -------------------------------------------------------------------------------------


def test_new_triples_count_and_reruns_do_not(ledger: Ledger) -> None:
    first = ledger.append(run(), now=DAY1, code_version="v")
    second = ledger.append(run(config={"window": 512}), now=DAY1, code_version="v")
    again = ledger.append(run(), now=DAY1, code_version="v")
    other_data = ledger.append(run(data_hash="f" * 64), now=DAY1, code_version="v")
    assert (first.counted, first.trial_index, first.trials) == (True, 1, 1)
    assert (second.counted, second.trial_index, second.trials) == (True, 2, 2)
    assert (again.counted, again.trial_index, again.trials) == (False, 1, 2)
    assert (other_data.counted, other_data.trial_index, other_data.trials) == (True, 3, 3)
    assert ledger.trial_count("test-family") == 3
    assert len(ledger) == 4
    assert ledger.verify_chain() == []


def test_runs_without_data_hash_still_dedupe(ledger: Ledger) -> None:
    a = ledger.append(run(data_hash=None), now=DAY1, code_version="v")
    b = ledger.append(run(data_hash=None), now=DAY1, code_version="v")
    assert (a.counted, b.counted) == (True, False)
    assert ledger.trial_count("test-family") == 1


@pytest.mark.parametrize(
    "overrides",
    [
        {"run_kind": "selftest", "kind": "selftest"},
        {"run_kind": "verify"},
        {"run_kind": "known_answer", "family": "ka-hashing"},
    ],
)
def test_uncounted_run_kinds(ledger: Ledger, overrides: dict[str, Any]) -> None:
    ledger.append(run(), now=DAY1, code_version="v")
    record = ledger.append(run(**overrides), now=DAY1, code_version="v")
    assert record.counted is False
    assert record.trial_index is None
    assert ledger.trial_count(record.family) == (1 if record.family == "test-family" else 0)


def test_abandoned_runs_count_and_keep_their_reason(ledger: Ledger) -> None:
    record = ledger.append(
        run(run_kind="abandoned", reason="stopped after the first fold"), now=DAY1, code_version="v"
    )
    assert record.counted is True
    assert record.reason == "stopped after the first fold"
    assert ledger.trial_count("test-family") == 1


def test_families_count_separately(ledger: Ledger) -> None:
    ledger.append(run(), now=DAY1, code_version="v")
    ledger.append(run(family="other"), now=DAY1, code_version="v")
    ledger.append(run(family=None), now=DAY1, code_version="v")
    assert [ledger.trial_count(f) for f in ("test-family", "other", None)] == [1, 1, 1]


def test_trial_statistic_and_returns_hash_are_stored(ledger: Ledger) -> None:
    record = ledger.append(run(statistic=0.25, returns_hash="0f" * 32), now=DAY1, code_version="v")
    assert record.statistic == 0.25
    assert record.returns_hash == "0f" * 32
    assert ledger.get(record.run_id) == record


def test_unique_index_refuses_a_second_counted_triple(ledger: Ledger) -> None:
    import sqlite3

    ledger.append(run(), now=DAY1, code_version="v")
    row = dict(ledger._conn.execute("SELECT * FROM runs").fetchone())
    row.pop("seq")
    row.update(run_id="r-20261207-0099", record_hash="1" * 64)
    columns = ", ".join(row)
    marks = ", ".join("?" for _ in row)
    with pytest.raises(sqlite3.IntegrityError, match="UNIQUE"):
        ledger._conn.execute(f"INSERT INTO runs ({columns}) VALUES ({marks})", tuple(row.values()))  # noqa: S608


TRIPLES = st.tuples(
    st.sampled_from(["exploration", "abandoned", "selftest", "verify"]),
    st.sampled_from(["fam-a", "fam-b"]),
    st.sampled_from([128, 256]),
    st.sampled_from(["c" * 64, "d" * 64]),
)


@settings(deadline=None)
@given(st.lists(TRIPLES, min_size=1, max_size=15))
def test_trial_count_is_the_number_of_distinct_counted_triples(
    runs: list[tuple[str, str, int, str]],
) -> None:
    with Ledger(":memory:") as ledger:
        records = []
        for run_kind, family, window, data in runs:
            extra = {"reason": "stopped"} if run_kind == "abandoned" else {}
            records.append(
                ledger.append(
                    run(
                        run_kind=run_kind,
                        family=family,
                        config={"window": window},
                        data_hash=data,
                        **extra,
                    ),
                    now=DAY1,
                    code_version="v",
                )
            )
        assert ledger.verify_chain() == []
        for family in ("fam-a", "fam-b"):
            distinct = {
                (w, d) for k, f, w, d in runs if f == family and k in ("exploration", "abandoned")
            }
            assert ledger.trial_count(family) == len(distinct)
            indexes = [r.trial_index for r in records if r.family == family and r.counted]
            assert indexes == list(range(1, len(distinct) + 1))
        for record in records:
            if record.run_kind in ("selftest", "verify"):
                assert record.trial_index is None


# Evaluation guardrail -------------------------------------------------------------------------


def test_confirmatory_run_inside_the_registration_is_accepted(
    ledger: Ledger, registered: Registration
) -> None:
    record = ledger.append(confirm(registered, family=None), now=DAY2, code_version="v")
    assert record.family == "test-family"
    assert record.registration_id == registered.registration_id
    assert record.status == "registered"
    assert record.segment == "evaluation"
    assert record.counted is True
    assert ledger.trial_count("test-family", run_kind="confirmatory") == 1


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"registration_id": "reg-20200101-01"}, "unknown registration reg-20200101-01"),
        ({"family": "other"}, "belongs to family test-family, not other"),
        ({"manifest_hash": "cd" * 32}, "manifest hash does not match"),
        ({"config": {"window": 256}}, "missing parameters: variant"),
        ({"config": {**GRID_CONFIG, "step": 1}}, "parameters outside the grid: step"),
        ({"config": {**GRID_CONFIG, "window": 1024}}, "window=1024 is not in the grid"),
        ({"config": {**GRID_CONFIG, "window": 256.0}}, "window=256.0 is not in the grid"),
        ({"config": [256]}, "configuration must be an object"),
    ],
)
def test_guardrail_refuses(
    ledger: Ledger, registered: Registration, overrides: dict[str, Any], message: str
) -> None:
    with pytest.raises(GuardrailError, match=message):
        ledger.append(confirm(registered, **overrides), now=DAY2, code_version="v")
    assert len(ledger) == 0


def test_guardrail_is_a_ledger_error() -> None:
    assert issubclass(GuardrailError, LedgerError)


def test_run_before_the_registration_is_refused(ledger: Ledger, registered: Registration) -> None:
    with pytest.raises(GuardrailError, match="was registered after this run"):
        ledger.append(confirm(registered), now=DAY0, code_version="v")


def test_one_pass_per_registration(ledger: Ledger, registered: Registration) -> None:
    ledger.append(confirm(registered), now=DAY2, code_version="v")
    with pytest.raises(GuardrailError, match="already evaluated this configuration"):
        ledger.append(confirm(registered), now=DAY2, code_version="v")
    other = {**GRID_CONFIG, "window": 512}
    ledger.append(confirm(registered, config=other), now=DAY2, code_version="v")
    assert ledger.trial_count("test-family", run_kind="confirmatory") == 2


def test_abandoned_pass_also_uses_up_the_configuration(
    ledger: Ledger, registered: Registration
) -> None:
    ledger.append(
        confirm(registered, run_kind="abandoned", reason="stopped early"),
        now=DAY2,
        code_version="v",
    )
    with pytest.raises(GuardrailError, match="already evaluated this configuration"):
        ledger.append(confirm(registered), now=DAY2, code_version="v")


def test_verify_runs_may_repeat_and_read_superseded_registrations(
    ledger: Ledger, registered: Registration, make_registration: MakeRegistration
) -> None:
    ledger.append(confirm(registered), now=DAY2, code_version="v")
    ledger.register(make_registration(supersedes=registered.registration_id), now=DAY2)
    check = ledger.append(confirm(registered, run_kind="verify"), now=DAY2, code_version="v")
    assert check.counted is False
    with pytest.raises(GuardrailError, match="superseded"):
        ledger.append(
            confirm(registered, config={**GRID_CONFIG, "window": 512}), now=DAY2, code_version="v"
        )


def test_amendment_after_an_evaluation_read_is_post_hoc(
    ledger: Ledger, registered: Registration, make_registration: MakeRegistration
) -> None:
    before = ledger.register(make_registration(supersedes=registered.registration_id), now=DAY1)
    assert before.post_hoc is False
    ledger.append(confirm(before), now=DAY2, code_version="v")
    after = ledger.register(make_registration(supersedes=before.registration_id), now=DAY2)
    assert after.post_hoc is True
    assert ledger.get_registration(before.registration_id).post_hoc is False
    ledger.append(confirm(after), now=DAY2, code_version="v")
    summary = ledger.family_summaries()[0]
    assert summary.evaluation_passes == 2
    assert summary.confirmatory_trials == 1
    assert summary.trials == 1


def test_exploration_on_calibration_needs_no_registration(ledger: Ledger) -> None:
    record = ledger.append(run(segment="calibration"), now=DAY1, code_version="v")
    assert record.status == "exploratory"
    assert record.registration_id is None


# Registration rules from the ADR 0006 clarifications ------------------------------------------


def test_new_registration_must_supersede_the_latest(
    ledger: Ledger, registered: Registration, make_registration: MakeRegistration
) -> None:
    with pytest.raises(LedgerError, match=f"must supersede {registered.registration_id}"):
        ledger.register(make_registration(), now=DAY1)
    second = ledger.register(make_registration(supersedes=registered.registration_id), now=DAY1)
    with pytest.raises(LedgerError, match=f"must supersede {second.registration_id}"):
        ledger.register(make_registration(supersedes=registered.registration_id), now=DAY1)
    assert len(ledger.list_registrations()) == 2
