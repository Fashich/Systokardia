"""Tests for re-execution by ``ledger verify`` (FR-L3, ADR 0006 section 2).

Every config, seed, result and table here is a test input.
"""

from __future__ import annotations

import json
import sqlite3
import tempfile
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from typer.testing import CliRunner

from conftest import TEST_SCHEMA, MakeRegistration, sample_table
from systokardia.cli.app import app
from systokardia.core import ConfigError, DataError
from systokardia.core.hashing import config_hash
from systokardia.core.rng import RunRng
from systokardia.core.selftest import SELFTEST_SEED, report_dict, run_selftest
from systokardia.data import DataHome
from systokardia.data.store import store_dataset
from systokardia.ledger import Ledger, RunInput
from systokardia.runs import (
    DEFAULT_RUNNERS,
    RunContext,
    RunnerRegistry,
    RunOutput,
    selftest_runner,
    verify_run,
)

DAY1 = datetime(2026, 12, 7, 9, 0, tzinfo=UTC)
DAY2 = datetime(2026, 12, 8, 9, 0, tzinfo=UTC)
CODE = "0.0.1+gtest"
runner = CliRunner()


def draws(context: RunContext) -> RunOutput:
    """A test runner: ``n`` seeded draws. Deterministic by construction."""
    n = int(context.config["n"])
    values = RunRng(context.seed).generator("draws").random(n).tolist()
    return RunOutput(result={"values": values}, metrics={"n": n, "first": values[0]})


def rows(context: RunContext) -> RunOutput:
    """A test runner that reads its datasets."""
    (local,) = context.datasets
    return RunOutput(result={"rows": local.record.row_count}, metrics={})


def registry(**runners: Any) -> RunnerRegistry:
    reg = RunnerRegistry()
    for kind, fn in runners.items():
        name = kind.replace("_", "-")
        reg.register(name, fn, reads_data=name == "test-rows")
    return reg


REG = registry(test_draws=draws, test_rows=rows)


def record_draws(ledger: Ledger, *, n: int = 3, seed: int = 11, **overrides: Any) -> str:
    output = draws(RunContext(config={"n": n}, seed=seed, datasets=()))
    values: dict[str, Any] = {
        "kind": "test-draws",
        "run_kind": "exploration",
        "config": {"n": n},
        "seed": seed,
        "family": "test-family",
        "result": output.result,
        "metrics": output.metrics,
    }
    values.update(overrides)
    return ledger.append(RunInput(**values), now=DAY1, code_version=CODE).run_id


def tamper(path: Path, sql: str, params: tuple[Any, ...]) -> None:
    """Change a stored record behind the ledger's back, as an attacker with the file could."""
    raw = sqlite3.connect(path, isolation_level=None)
    try:
        raw.execute("DROP TRIGGER runs_no_update")
        raw.execute(sql, params)
    finally:
        raw.close()


@pytest.fixture
def home(tmp_path: Path) -> DataHome:
    return DataHome.resolve(tmp_path / "home")


@pytest.fixture
def ledger(tmp_path: Path) -> Iterator[Ledger]:
    with Ledger(tmp_path / "ledger.sqlite3") as handle:
        yield handle


# ---------------------------------------------------------------- registry


def test_registry_rejects_duplicates_and_bad_names() -> None:
    reg = RunnerRegistry()
    reg.register("test-draws", draws)
    assert reg.get("test-draws") == (draws, False)
    assert reg.get("other") is None
    assert reg.kinds() == ("test-draws",)
    with pytest.raises(ConfigError, match="already"):
        reg.register("test-draws", draws)
    with pytest.raises(ConfigError, match="kind"):
        reg.register("", draws)


def test_default_registry_has_the_re_executable_kinds() -> None:
    assert DEFAULT_RUNNERS.kinds() == (
        "selftest",
        "synthetic-zero-edge",
        "validation-bootstrap",
        "validation-calibration",
        "validation-correction",
        "validation-pbo",
        "validation-selection",
        "validation-single",
    )


# ---------------------------------------------------------------- pass, fail, diff


def test_a_faithful_run_passes_and_is_recorded_as_verify(ledger: Ledger, home: DataHome) -> None:
    run_id = record_draws(ledger)
    before = ledger.trial_count("test-family")
    report = verify_run(ledger, run_id, home=home, registry=REG, now=DAY2, code_version=CODE)
    assert report.outcome == "pass"
    assert report.differences == ()
    assert report.warnings == ()
    assert report.verify_run_id is not None
    verify = ledger.get(report.verify_run_id)
    original = ledger.get(run_id)
    assert (verify.run_kind, verify.kind, verify.counted) == ("verify", "test-draws", False)
    assert (verify.config_hash, verify.seed, verify.family) == (
        original.config_hash,
        original.seed,
        original.family,
    )
    assert verify.result_hash == original.result_hash
    assert verify.metrics == {"verified_run": run_id, "outcome": "pass", "differences": 0}
    assert ledger.trial_count("test-family") == before
    assert ledger.verify_chain() == []


def test_a_wrong_recorded_result_fails_with_a_precise_diff(ledger: Ledger, home: DataHome) -> None:
    run_id = record_draws(ledger, result={"values": [0.5]}, metrics={"n": 3, "first": 0.5})
    report = verify_run(ledger, run_id, home=home, registry=REG, now=DAY2, code_version=CODE)
    assert report.outcome == "fail"
    fields = {d.field: d for d in report.differences}
    assert set(fields) == {"result_hash", "metrics.first"}
    assert fields["result_hash"].recorded == ledger.get(run_id).result_hash
    assert fields["result_hash"].recomputed == report.recomputed_result_hash
    assert fields["metrics.first"].recorded == 0.5
    assert report.verify_run_id is not None
    assert ledger.get(report.verify_run_id).metrics["outcome"] == "fail"


def test_metric_diff_covers_missing_and_extra_keys(ledger: Ledger, home: DataHome) -> None:
    good = draws(RunContext(config={"n": 3}, seed=11, datasets=()))
    run_id = record_draws(ledger, metrics={"n": 3, "old": 1})
    report = verify_run(ledger, run_id, home=home, registry=REG, now=DAY2, code_version=CODE)
    fields = {d.field: (d.recorded, d.recomputed) for d in report.differences}
    assert fields == {"metrics.old": (1, None), "metrics.first": (None, good.metrics["first"])}


def test_int_and_float_metrics_are_different(ledger: Ledger, home: DataHome) -> None:
    good = draws(RunContext(config={"n": 3}, seed=11, datasets=()))
    run_id = record_draws(ledger, metrics={**good.metrics, "n": 3.0})
    report = verify_run(ledger, run_id, home=home, registry=REG, now=DAY2, code_version=CODE)
    assert [d.field for d in report.differences] == ["metrics.n"]


def test_code_version_change_warns(ledger: Ledger, home: DataHome) -> None:
    run_id = record_draws(ledger)
    report = verify_run(
        ledger, run_id, home=home, registry=REG, now=DAY2, code_version="0.0.1+gother.dirty"
    )
    assert report.outcome == "pass"
    (warning,) = report.warnings
    assert CODE in warning
    assert "0.0.1+gother.dirty" in warning
    assert "uncommitted" in warning


def test_record_false_writes_nothing(ledger: Ledger, home: DataHome) -> None:
    run_id = record_draws(ledger)
    report = verify_run(
        ledger, run_id, home=home, registry=REG, now=DAY2, code_version=CODE, record=False
    )
    assert (report.outcome, report.verify_run_id) == ("pass", None)
    assert len(ledger) == 1


# ---------------------------------------------------------------- refusals


def test_an_unregistered_kind_is_never_a_pass(ledger: Ledger, home: DataHome) -> None:
    run_id = record_draws(ledger, kind="ecg")
    report = verify_run(ledger, run_id, home=home, registry=REG, now=DAY2, code_version=CODE)
    assert report.outcome == "not_re_executable"
    assert report.verify_run_id is None
    assert report.differences == ()
    assert len(ledger) == 1


def test_a_tampered_record_fails_the_chain_and_runs_nothing(tmp_path: Path, home: DataHome) -> None:
    path = tmp_path / "tampered.sqlite3"
    with Ledger(path) as ledger:
        run_id = record_draws(ledger)
    tamper(path, "UPDATE runs SET result_hash = ? WHERE run_id = ?", ("0" * 64, run_id))
    calls: list[RunContext] = []

    def spy(context: RunContext) -> RunOutput:
        calls.append(context)
        return draws(context)

    with Ledger(path) as ledger:
        report = verify_run(ledger, run_id, home=home, registry=registry(test_draws=spy), now=DAY2)
        assert report.outcome == "chain_broken"
        assert any("record hash" in p for p in report.chain_problems)
        assert calls == []
        assert len(ledger) == 1


def test_selftest_runs_with_another_seed_are_refused(ledger: Ledger, home: DataHome) -> None:
    report = report_dict(run_selftest())
    run_id = ledger.append(
        RunInput(
            kind="selftest",
            run_kind="selftest",
            config={"checks": [c["name"] for c in report["checks"]]},
            seed=SELFTEST_SEED + 1,
            result=report,
        ),
        now=DAY1,
        code_version=CODE,
    ).run_id
    with pytest.raises(ConfigError, match="seed"):
        verify_run(ledger, run_id, home=home, now=DAY2, code_version=CODE)


def test_selftest_with_unknown_check_is_refused(ledger: Ledger, home: DataHome) -> None:
    run_id = ledger.append(
        RunInput(
            kind="selftest",
            run_kind="selftest",
            config={"checks": ["no-such-check"]},
            seed=SELFTEST_SEED,
            result={},
        ),
        now=DAY1,
        code_version=CODE,
    ).run_id
    with pytest.raises(ConfigError, match="no-such-check"):
        verify_run(ledger, run_id, home=home, now=DAY2, code_version=CODE)


# ---------------------------------------------------------------- datasets


def test_runs_with_a_cached_dataset_get_it(ledger: Ledger, home: DataHome) -> None:
    stored = store_dataset(
        home,
        ledger,
        sample_table(),
        schema=TEST_SCHEMA,
        provider="test",
        symbol="TESTUSDT",
        dataset="trades",
        period="2024-01",
        source_hashes={"test-source.csv": "d" * 64},
    )
    run_id = ledger.append(
        RunInput(
            kind="test-rows",
            run_kind="exploration",
            config={},
            seed=0,
            data_hash=stored.content_hash,
            result={"rows": stored.row_count},
        ),
        now=DAY1,
        code_version=CODE,
    ).run_id
    report = verify_run(ledger, run_id, home=home, registry=REG, now=DAY2, code_version=CODE)
    assert report.outcome == "pass"
    path = home.parquet_path("test", "TESTUSDT", "trades", "2024-01")
    path.chmod(0o644)
    path.unlink()
    with pytest.raises(DataError) as error:
        verify_run(ledger, run_id, home=home, registry=REG, now=DAY2, code_version=CODE)
    message = str(error.value)
    assert str(path) in message
    assert "test-source.csv" in message
    assert "manifest" in message


def test_unknown_data_hash_names_the_manifest(ledger: Ledger, home: DataHome) -> None:
    run_id = ledger.append(
        RunInput(
            kind="test-rows",
            run_kind="exploration",
            config={},
            seed=0,
            data_hash="e" * 64,
            manifest_hash="ab" * 32,
            result={},
        ),
        now=DAY1,
        code_version=CODE,
    ).run_id
    with pytest.raises(DataError, match="ab" * 32):
        verify_run(ledger, run_id, home=home, registry=REG, now=DAY2, code_version=CODE)


# ---------------------------------------------------------------- run kinds


def test_known_answer_runs_are_verified_in_their_family(ledger: Ledger, home: DataHome) -> None:
    run_id = record_draws(ledger, run_kind="known_answer", family="ka-draws")
    report = verify_run(ledger, run_id, home=home, registry=REG, now=DAY2, code_version=CODE)
    assert report.verify_run_id is not None
    verify = ledger.get(report.verify_run_id)
    assert (verify.family, verify.run_kind, verify.counted) == ("ka-draws", "verify", False)


def test_confirmatory_runs_verify_against_a_superseded_registration(
    ledger: Ledger, home: DataHome, make_registration: MakeRegistration
) -> None:
    first = ledger.register(make_registration(), now=DAY1)
    config = {"window": 256, "variant": "log-interval"}
    output = RunOutput(result={"ok": True}, metrics={})

    def fixed(context: RunContext) -> RunOutput:
        return output

    run_id = ledger.append(
        RunInput(
            kind="test-fixed",
            run_kind="confirmatory",
            config=config,
            seed=7,
            data_hash="e" * 64,
            registration_id=first.registration_id,
            segment="evaluation",
            manifest_hash="ab" * 32,
            result=output.result,
        ),
        now=DAY1,
        code_version=CODE,
    ).run_id
    ledger.register(make_registration(supersedes=first.registration_id), now=DAY1)
    trials = ledger.trial_count(first.family)
    reg = registry(test_fixed=fixed)
    report = verify_run(ledger, run_id, home=home, registry=reg, now=DAY2, code_version=CODE)
    assert report.outcome == "pass"
    assert report.verify_run_id is not None
    verify = ledger.get(report.verify_run_id)
    assert verify.registration_id == first.registration_id
    assert ledger.trial_count(first.family) == trials


# ---------------------------------------------------------------- determinism


@settings(max_examples=25, deadline=None)
@given(seed=st.integers(min_value=0, max_value=2**63 - 1), n=st.integers(min_value=1, max_value=50))
def test_re_execution_is_deterministic(seed: int, n: int) -> None:
    once = draws(RunContext(config={"n": n}, seed=seed, datasets=()))
    twice = draws(RunContext(config={"n": n}, seed=seed, datasets=()))
    assert config_hash(once.result) == config_hash(twice.result)
    with tempfile.TemporaryDirectory() as folder:
        home = DataHome.resolve(Path(folder) / "home")
        with Ledger(Path(folder) / "ledger.sqlite3") as ledger:
            run_id = record_draws(ledger, n=n, seed=seed)
            report = verify_run(
                ledger, run_id, home=home, registry=REG, now=DAY2, code_version=CODE
            )
            assert report.outcome == "pass"


# ---------------------------------------------------------------- CLI


@pytest.mark.usefixtures("cli_env")
def test_cli_verifies_a_selftest_run() -> None:
    assert runner.invoke(app, ["selftest"]).exit_code == 0
    with Ledger(DataHome.resolve(None).ledger_path) as ledger:
        (run,) = ledger.list_runs()
    result = runner.invoke(app, ["ledger", "verify", run.run_id])
    assert result.exit_code == 0, result.output
    assert "pass" in result.output
    assert "hash chain verified" in result.output
    as_json = runner.invoke(app, ["ledger", "verify", run.run_id, "--json"])
    payload = json.loads(as_json.output)
    assert payload["outcome"] == "pass"
    assert payload["verify_run_id"].startswith("r-")
    with Ledger(DataHome.resolve(None).ledger_path) as ledger:
        kinds = [r.run_kind for r in ledger.list_runs()]
    assert kinds == ["selftest", "verify", "verify"]


@pytest.mark.usefixtures("cli_env")
def test_cli_reports_unregistered_kinds_and_missing_runs() -> None:
    path = DataHome.resolve(None).ledger_path
    path.parent.mkdir(parents=True, exist_ok=True)
    with Ledger(path) as ledger:
        run_id = record_draws(ledger, kind="ecg")
    result = runner.invoke(app, ["ledger", "verify", run_id])
    assert result.exit_code == 2
    assert "not re-executable yet" in result.output
    assert "pass" not in result.output.replace("passed", "")
    missing = runner.invoke(app, ["ledger", "verify", "r-20260101-0001"])
    assert missing.exit_code == 1
    assert "no run with id" in missing.output


@pytest.mark.usefixtures("cli_env")
def test_cli_fails_on_a_broken_chain() -> None:
    path = DataHome.resolve(None).ledger_path
    path.parent.mkdir(parents=True, exist_ok=True)
    assert runner.invoke(app, ["selftest"]).exit_code == 0
    tamper(path, "UPDATE runs SET seed = 1", ())
    with Ledger(path) as ledger:
        (run,) = ledger.list_runs()
    result = runner.invoke(app, ["ledger", "verify", run.run_id])
    assert result.exit_code == 1
    assert "hash chain" in result.output


@pytest.mark.parametrize("config", [{"checks": "sha256-known-answer"}, {"checks": [1]}, []])
def test_selftest_runner_refuses_malformed_configs(config: Any) -> None:
    with pytest.raises(ConfigError, match="selftest config"):
        selftest_runner(RunContext(config=config, seed=SELFTEST_SEED, datasets=()))


def test_a_data_reading_runner_without_data_gets_no_datasets(
    ledger: Ledger, home: DataHome
) -> None:
    def no_data(context: RunContext) -> RunOutput:
        return RunOutput(result={"datasets": len(context.datasets)})

    reg = RunnerRegistry()
    reg.register("test-none", no_data, reads_data=True)
    run_id = ledger.append(
        RunInput(
            kind="test-none", run_kind="exploration", config={}, seed=0, result={"datasets": 0}
        ),
        now=DAY1,
        code_version=CODE,
    ).run_id
    report = verify_run(ledger, run_id, home=home, registry=reg, now=DAY2, code_version=CODE)
    assert report.outcome == "pass"
