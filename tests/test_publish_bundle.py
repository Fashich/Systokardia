"""Tests for the static public bundle (P1-38) and the shared canonical-JSON vectors.

Every record here is built from test values; no real data is read.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

import bundle_fixture
from systokardia.cli.app import app
from systokardia.core import ConfigError, DataError, LedgerError
from systokardia.core.hashing import canonical_json, config_hash, sha256_hex
from systokardia.data.publication import FOOTER, check_exportable, check_series_publishable
from systokardia.ledger import GENESIS_HASH, DatasetInput, Ledger, RunInput
from systokardia.publish import LocalIdentity, build_bundle, export_static, verify_bundle
from systokardia.publish import bundle as bundle_module
from systokardia.publish.vectors import build_vectors, render
from systokardia.runs.known_answers import ZeroEdgeConfig, record_zero_edge

NOW = datetime(2026, 12, 12, 8, 0, 0, tzinfo=UTC)
LATER = datetime(2026, 12, 12, 9, 30, 0, tzinfo=UTC)
VECTORS = Path(__file__).parent / "vectors" / "canonical_json.json"
#: An identity that matches nothing in the test records.
NOBODY = LocalIdentity(paths=(), names=())


def dataset_input(**overrides: Any) -> DatasetInput:
    """A dataset record built from test values only."""
    values: dict[str, Any] = {
        "provider": "binance-vision",
        "symbol": "TESTSYM",
        "dataset": "aggtrades",
        "period": "2024-06",
        "source_hashes": {"test-source.zip": "ef" * 32},
        "file_hash": "aa" * 32,
        "content_hash": "bb" * 32,
        "row_count": 3,
        "table_schema": {"name": "test", "columns": []},
        "normalization_version": 1,
        "report": {"rows": 3, "share": 0.25, "tiny": 1e-05},
        "provenance": {
            "accessed_at": "2026-12-08T03:16:41Z",
            "terms": {"title": "Test terms", "version": "1.0"},
            "sources": [{"name": "test-source.zip", "url": "https://example.test/test-source.zip"}],
        },
    }
    values.update(overrides)
    return DatasetInput.model_validate(values)


def selftest_run() -> RunInput:
    return RunInput(
        kind="selftest", run_kind="selftest", config={"w": 1.0}, seed=1, result={"x": 0.5}
    )


@pytest.fixture
def ledger(tmp_path: Path) -> Iterator[Ledger]:
    with Ledger(tmp_path / "ledger.sqlite") as handle:
        yield handle


@pytest.fixture
def filled(ledger: Ledger) -> Ledger:
    ledger.record_dataset(dataset_input(), now=NOW)
    ledger.append(selftest_run(), now=NOW, code_version="test")
    ledger.record_dataset(dataset_input(period="2024-07"), now=LATER)
    return ledger


def read_tree(root: Path) -> dict[str, bytes]:
    return {
        p.relative_to(root).as_posix(): p.read_bytes()
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


# ---------------------------------------------------------------- bundle content


def test_bundle_holds_only_the_allowlisted_files(filled: Ledger, tmp_path: Path) -> None:
    result = export_static(filled, tmp_path / "out", NOBODY)
    files = read_tree(tmp_path / "out")
    assert set(files) == {
        "ATTRIBUTION.md",
        "NOTICE.md",
        "manifest.json",
        "ledger/chain.json",
        "ledger/records/000001-dataset-ds-20261212-0001.json",
        "ledger/records/000002-run-r-20261212-0001.json",
        "ledger/records/000003-dataset-ds-20261212-0002.json",
        "datasets/ds-20261212-0001.json",
        "datasets/ds-20261212-0002.json",
    }
    assert (result.records, result.datasets) == (3, 2)
    assert [f.path for f in result.files] == sorted(files)


def test_record_files_are_exactly_the_hashed_text(filled: Ledger, tmp_path: Path) -> None:
    export_static(filled, tmp_path / "out", NOBODY)
    root = tmp_path / "out"
    chain = json.loads((root / "ledger/chain.json").read_text(encoding="ascii"))
    assert chain["genesis_hash"] == GENESIS_HASH
    previous = GENESIS_HASH
    for entry in chain["records"]:
        data = (root / entry["file"]).read_bytes()
        assert sha256_hex(data) == entry["record_hash"]
        body = json.loads(data)
        assert body["prev_hash"] == previous
        # Re-canonicalizing the parsed record gives the same bytes, floats included.
        assert canonical_json(body).encode("ascii") == data
        previous = entry["record_hash"]
    assert chain["tip_hash"] == previous == filled.chain_entries()[-1].record_hash


def test_manifest_lists_every_file_and_hashes_itself(filled: Ledger, tmp_path: Path) -> None:
    result = export_static(filled, tmp_path / "out", NOBODY)
    files = read_tree(tmp_path / "out")
    manifest = json.loads(files.pop("manifest.json"))
    assert manifest["schema_version"] == 1
    assert manifest["as_of"] == "2026-12-12T09:30:00Z"
    assert manifest["ledger_tip"] == result.ledger_tip
    assert manifest["files"] == [
        {"path": path, "sha256": sha256_hex(data), "bytes": len(data)}
        for path, data in sorted(files.items())
    ]
    bundle_hash = manifest.pop("bundle_hash")
    assert bundle_hash == config_hash(manifest) == result.bundle_hash


def test_dataset_files_carry_provenance_only(filled: Ledger, tmp_path: Path) -> None:
    export_static(filled, tmp_path / "out", NOBODY)
    data = json.loads((tmp_path / "out/datasets/ds-20261212-0001.json").read_text("ascii"))
    assert sorted(data) == sorted(
        [
            "dataset_id",
            "record_hash",
            "provider",
            "symbol",
            "dataset",
            "period",
            "source_hashes",
            "file_hash",
            "content_hash",
            "row_count",
            "table_schema",
            "normalization_version",
            "terms",
            "accessed_at",
        ]
    )
    assert data["terms"] == {"title": "Test terms", "version": "1.0"}
    assert data["accessed_at"] == "2026-12-08T03:16:41Z"


def test_notices_carry_attribution_and_footer(filled: Ledger, tmp_path: Path) -> None:
    export_static(filled, tmp_path / "out", NOBODY)
    attribution = (tmp_path / "out/ATTRIBUTION.md").read_text("ascii")
    notice = (tmp_path / "out/NOTICE.md").read_text("ascii")
    assert "## Binance Vision" in attribution
    assert "CC BY-NC-SA 4.0" in attribution
    assert "not affiliated with" in attribution
    assert "ECB" not in attribution
    assert FOOTER in attribution
    assert FOOTER in notice
    assert "does not prove that the computations were run honestly" in notice


def test_ecb_data_brings_its_attribution(ledger: Ledger, tmp_path: Path) -> None:
    ledger.record_dataset(dataset_input(provider="ecb", symbol="USD", dataset="exr"), now=NOW)
    export_static(ledger, tmp_path / "out", NOBODY)
    attribution = (tmp_path / "out/ATTRIBUTION.md").read_text("ascii")
    assert "Source: ECB statistics." in attribution
    assert "Binance" not in attribution


def test_an_empty_ledger_exports_an_empty_chain(ledger: Ledger, tmp_path: Path) -> None:
    result = export_static(ledger, tmp_path / "out", NOBODY)
    manifest = json.loads((tmp_path / "out/manifest.json").read_text("ascii"))
    assert (manifest["ledger_tip"], manifest["as_of"]) == (GENESIS_HASH, None)
    assert result.records == 0
    assert "references no third-party data" in (tmp_path / "out/ATTRIBUTION.md").read_text()


def test_export_is_byte_identical_twice(filled: Ledger, tmp_path: Path) -> None:
    first = export_static(filled, tmp_path / "a", NOBODY)
    second = export_static(filled, tmp_path / "b", NOBODY)
    a, b = read_tree(tmp_path / "a"), read_tree(tmp_path / "b")
    assert a == b
    assert first.bundle_hash == second.bundle_hash
    for data in a.values():
        text = data.decode("ascii")
        assert "\r" not in text
        assert not data.startswith(b"\xef\xbb\xbf")


def test_json_files_end_with_one_newline_and_records_with_none(
    filled: Ledger, tmp_path: Path
) -> None:
    export_static(filled, tmp_path / "out", NOBODY)
    for path, data in read_tree(tmp_path / "out").items():
        if path.startswith("ledger/records/"):
            assert not data.endswith(b"\n")
        else:
            assert data.endswith(b"\n")
            assert not data.endswith(b"\n\n")


# ---------------------------------------------------------------- refusals


def test_synthetic_dataset_blocks_the_export_and_is_named(ledger: Ledger, tmp_path: Path) -> None:
    ledger.record_dataset(dataset_input(), now=NOW)
    fake = ledger.record_dataset(
        dataset_input(provider="synthetic", dataset="synthetic-fgn-1", synthetic=True), now=NOW
    )
    with pytest.raises(DataError, match="synthetic") as info:
        export_static(ledger, tmp_path / "out", NOBODY)
    message = str(info.value)
    assert fake.dataset_id in message
    assert "separate data home" in message
    assert "docs/DEPLOY.md" in message
    assert not (tmp_path / "out").exists()


def test_known_answer_runs_block_the_export(ledger: Ledger, tmp_path: Path) -> None:
    record = record_zero_edge(
        ledger, ZeroEdgeConfig(n_obs=10, n_strategies=2, sigma=0.01), seed=1, now=NOW
    )
    with pytest.raises(DataError, match="known_answer") as info:
        export_static(ledger, tmp_path / "out", NOBODY)
    assert record.run_id in str(info.value)


def test_unknown_provider_blocks_the_export(ledger: Ledger, tmp_path: Path) -> None:
    ledger.record_dataset(dataset_input(provider="testprov"), now=NOW)
    with pytest.raises(DataError, match="no public publication policy"):
        export_static(ledger, tmp_path / "out", NOBODY)


def test_many_blockers_are_counted(ledger: Ledger, tmp_path: Path) -> None:
    for month in range(1, 13):
        ledger.record_dataset(dataset_input(provider="testprov", period=f"2024-{month:02d}"))
    with pytest.raises(DataError, match="and 2 more"):
        export_static(ledger, tmp_path / "out", NOBODY)


def test_local_paths_block_the_export(ledger: Ledger, tmp_path: Path) -> None:
    provenance = {"accessed_at": "2026-12-08T03:16:41Z", "note": "C:\\Users\\someone\\x.zip"}
    ledger.record_dataset(dataset_input(provenance=provenance), now=NOW)
    with pytest.raises(DataError, match=r"absolute path.*owner decision"):
        export_static(ledger, tmp_path / "out", NOBODY)


@pytest.mark.parametrize(
    ("text", "leaks"),
    [
        ("https://data.binance.vision/data/spot/x.zip", False),
        ("plain words and hashes 0123abcd", False),
        ("D:/work/data", True),
        ("c:\\x", True),
        ("\\\\server\\share", True),
        ('"/home/someone/x"', True),
        ("/Users/someone/x", True),
        ("stored under /srv/home-data/x", False),
        ("seen at /opt/site/thing", False),
        ("by Tester on box", True),
        ("Testerman", False),
        ("in /data/root/systokardia/raw", True),
        ("in /data/rootless", False),
    ],
)
def test_local_identity_finds_leaks(text: str, leaks: bool) -> None:
    identity = LocalIdentity(paths=("/data/root/systokardia", "C:"), names=("tester", "ab"))
    assert bool(identity.leaks(text)) is leaks


def test_current_identity_includes_the_given_paths(tmp_path: Path) -> None:
    identity = LocalIdentity.current(tmp_path)
    assert str(tmp_path.resolve()) in identity.paths
    assert identity.leaks(f"file at {tmp_path.resolve() / 'x'}")


def test_out_must_be_new_or_empty(filled: Ledger, tmp_path: Path) -> None:
    (tmp_path / "busy").mkdir()
    (tmp_path / "busy" / "keep.txt").write_text("x")
    with pytest.raises(DataError, match="not an empty directory"):
        export_static(filled, tmp_path / "busy", NOBODY)
    (tmp_path / "file").write_text("x")
    with pytest.raises(DataError, match="not an empty directory"):
        export_static(filled, tmp_path / "file", NOBODY)
    (tmp_path / "empty").mkdir()
    export_static(filled, tmp_path / "empty", NOBODY)
    assert (tmp_path / "empty" / "manifest.json").is_file()


def test_size_limits_are_enforced(filled: Ledger, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bundle_module, "MAX_FILE_BYTES", 100)
    with pytest.raises(DataError, match="limit is 100 bytes per file"):
        build_bundle(filled, NOBODY)
    monkeypatch.setattr(bundle_module, "MAX_FILE_BYTES", 25 * 1024 * 1024)
    monkeypatch.setattr(bundle_module, "MAX_FILES", 3)
    with pytest.raises(DataError, match="site limit is 3"):
        build_bundle(filled, NOBODY)


def test_a_broken_chain_is_not_exported(tmp_path: Path) -> None:
    path = tmp_path / "ledger.sqlite"
    with Ledger(path) as handle:
        handle.record_dataset(dataset_input(), now=NOW)
    raw = sqlite3.connect(path)
    try:
        raw.execute("DROP TRIGGER datasets_no_update")
        raw.execute("UPDATE datasets SET row_count = 4")
        raw.commit()
    finally:
        raw.close()
    with Ledger(path) as handle, pytest.raises(LedgerError, match="chain is broken"):
        export_static(handle, tmp_path / "out", NOBODY)


def test_series_are_never_published_yet(ledger: Ledger) -> None:
    binance = ledger.record_dataset(dataset_input(), now=NOW)
    ecb = ledger.record_dataset(dataset_input(provider="ecb", dataset="exr"), now=NOW)
    check_exportable(ecb)
    with pytest.raises(DataError, match="aggregates only"):
        check_series_publishable(binance)
    # Fails closed until unmodified ECB series are added (ADR 0009 Tier E).
    with pytest.raises(DataError, match="not implemented yet"):
        check_series_publishable(ecb)


# ---------------------------------------------------------------- CLI


def test_cli_export_static(filled: Ledger, tmp_path: Path) -> None:
    runner = CliRunner()
    ledger_path = str(tmp_path / "ledger.sqlite")
    home = str(tmp_path / "home")
    out = tmp_path / "site"
    result = runner.invoke(
        app, ["export-static", "--out", str(out), "--ledger", ledger_path, "--home", home]
    )
    assert result.exit_code == 0, result.output
    assert "wrote 9 files" in result.output
    assert "records 3  datasets 2" in result.output
    again = runner.invoke(
        app,
        ["export-static", "--out", str(tmp_path / "s2"), "--ledger", ledger_path, "--json"],
    )
    payload = json.loads(again.output)
    assert payload["records"] == 3
    assert len(payload["files"]) == 9
    assert read_tree(out) == read_tree(tmp_path / "s2")
    busy = runner.invoke(app, ["export-static", "--out", str(out), "--ledger", ledger_path])
    assert busy.exit_code == 1
    assert "not an empty directory" in busy.output


@pytest.mark.usefixtures("cli_env")
def test_a_recorded_selftest_passes_the_export(tmp_path: Path) -> None:
    """The selftest command records by default; that ledger must stay publishable."""
    runner = CliRunner()
    assert runner.invoke(app, ["selftest"]).exit_code == 0
    out = tmp_path / "site"
    exported = runner.invoke(app, ["export-static", "--out", str(out)])
    assert exported.exit_code == 0, exported.output
    assert "records 1  datasets 0" in exported.output
    checked = runner.invoke(app, ["verify-static", str(out)])
    assert checked.exit_code == 0, checked.output
    (name,) = (out / "ledger" / "records").iterdir()
    record = json.loads(name.read_text(encoding="utf-8"))
    assert (record["kind"], record["run_kind"]) == ("selftest", "selftest")
    assert (record["counted"], record["data_hash"]) == (False, None)


# ---------------------------------------------------------------- vectors


def test_bundle_fixture_is_current_and_verifies(tmp_path: Path) -> None:
    assert bundle_fixture.TARGET.read_text(encoding="utf-8") == bundle_fixture.render()
    files = bundle_fixture.build_files()
    for path, text in files.items():
        target = tmp_path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8", newline="\n")
    assert verify_bundle(tmp_path).records == 4
    chain = json.loads(files["ledger/chain.json"])
    types = [entry["record_type"] for entry in chain["records"]]
    assert types == ["dataset", "run", "family", "registration"]


def test_vector_file_is_current() -> None:
    assert VECTORS.read_text(encoding="utf-8") == render()


def test_vectors_match_the_implementation() -> None:
    vectors = build_vectors()
    names = [case["name"] for case in vectors["cases"]]
    assert len(names) == len(set(names))
    for case in vectors["cases"]:
        canonical = canonical_json(json.loads(case["input"]))
        assert canonical == case["canonical"], case["name"]
        assert sha256_hex(canonical.encode("ascii")) == case["sha256"]
        assert case["input"] != case["canonical"] or case["input"] in ("{}", "[]", '""')
    for case in vectors["rejects"]:
        with pytest.raises(ConfigError):
            canonical_json(json.loads(case["input"]))


def test_vectors_cover_the_special_cases() -> None:
    by_name = {case["name"]: case["canonical"] for case in build_vectors()["cases"]}
    assert by_name["integer and float differ"] == "[1,1.0,-1,-1.0,0,0.0,-0.0]"
    assert by_name["key order by code point, not UTF-16 unit"].startswith('{"\\u00e9":3,"\\uffff"')
    assert "1e-05" in by_name["small floats"]
    assert "1e+16" in by_name["large floats"]
    assert "\\ud83d\\ude00" in by_name["non-ascii strings"]
