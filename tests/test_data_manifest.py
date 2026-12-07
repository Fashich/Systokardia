"""Reproducibility manifests (ADR 0004 decision 4). Every file here is a hand-built test input."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from provider_fixtures import write_file
from systokardia.core.errors import DataError
from systokardia.data import DataHome
from systokardia.data.manifest import (
    Manifest,
    ManifestFile,
    load_manifest,
    manifest_from_records,
    verify_manifest,
    write_manifest,
)
from systokardia.ledger import DatasetInput, DatasetRecord, Ledger

ONE, TWO = b"first test file", b"second test file"


def entry(name: str, data: bytes) -> ManifestFile:
    return ManifestFile(
        name=name,
        url=f"https://data.binance.vision/data/test/{name}",
        sha256=hashlib.sha256(data).hexdigest(),
        cache_path=f"binance-vision/TESTUSDT/aggtrades/{name}",
    )


def manifest() -> Manifest:
    return Manifest(
        title="test case study",
        provider="binance-vision",
        dataset="aggtrades",
        terms_version="1.0",
        files=(entry("one.zip", ONE), entry("two.zip", TWO)),
    )


def test_write_and_load_round_trip(tmp_path: Path) -> None:
    path = write_manifest(manifest(), tmp_path / "m.json")
    assert load_manifest(path) == manifest()
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["manifest_version"] == 1
    assert [f["name"] for f in data["files"]] == ["one.zip", "two.zip"]


def test_write_never_replaces(tmp_path: Path) -> None:
    path = write_manifest(manifest(), tmp_path / "m.json")
    with pytest.raises(DataError, match="already exists"):
        write_manifest(manifest(), path)


def test_load_reports_bad_files(tmp_path: Path) -> None:
    with pytest.raises(DataError, match="cannot read"):
        load_manifest(tmp_path / "missing.json")
    bad = write_file(tmp_path / "bad.json", b"{not json")
    with pytest.raises(DataError, match="not a valid manifest"):
        load_manifest(bad)
    wrong = write_file(tmp_path / "wrong.json", json.dumps({"files": []}).encode())
    with pytest.raises(DataError, match="not a valid manifest"):
        load_manifest(wrong)


def test_names_and_cache_paths_cannot_leave_their_folder() -> None:
    for name in ("../x.zip", "a/b.zip", ".hidden", ""):
        with pytest.raises(ValueError, match="name"):
            ManifestFile(name=name, url="https://x/y", sha256="a" * 64, cache_path="p/x.zip")
    for cache_path in ("../a/x.zip", "/abs/x.zip", "a/../x.zip", "a\\x.zip"):
        with pytest.raises(ValueError, match="cache_path"):
            ManifestFile(name="x.zip", url="https://x/y", sha256="a" * 64, cache_path=cache_path)


def test_names_must_be_unique() -> None:
    with pytest.raises(ValueError, match="more than once"):
        Manifest(
            title="t",
            provider="p",
            dataset="d",
            terms_version="1",
            files=(entry("one.zip", ONE), entry("one.zip", ONE)),
        )


def test_verify_a_download_folder(tmp_path: Path) -> None:
    folder = tmp_path / "downloads"
    write_file(folder / "one.zip", ONE)
    write_file(folder / "two.zip", b"changed")
    checks = verify_manifest(manifest(), directory=folder)
    assert [(c.name, c.status) for c in checks] == [("one.zip", "ok"), ("two.zip", "mismatch")]
    assert checks[1].actual == hashlib.sha256(b"changed").hexdigest()
    assert checks[0].path == folder / "one.zip"


def test_verify_the_raw_cache_of_a_home(tmp_path: Path) -> None:
    home = DataHome.resolve(tmp_path / "home")
    write_file(home.raw_dir / "binance-vision/TESTUSDT/aggtrades/one.zip", ONE)
    checks = verify_manifest(manifest(), home=home)
    assert [(c.name, c.status) for c in checks] == [("one.zip", "ok"), ("two.zip", "missing")]
    assert checks[1].actual is None


def test_verify_needs_exactly_one_place_to_look(tmp_path: Path) -> None:
    with pytest.raises(DataError, match="exactly one"):
        verify_manifest(manifest())
    with pytest.raises(DataError, match="exactly one"):
        verify_manifest(manifest(), directory=tmp_path, home=DataHome.resolve(tmp_path / "h"))


def _record(
    tmp_path: Path, symbol: str, period: str, provenance: dict[str, object]
) -> DatasetRecord:
    with Ledger(tmp_path / f"{symbol}{period}.sqlite") as ledger:
        return ledger.record_dataset(
            DatasetInput(
                provider="binance-vision",
                symbol=symbol,
                dataset="aggtrades",
                period=period,
                file_hash="aa" * 32,
                content_hash="bb" * 32,
                row_count=1,
                table_schema={},
                normalization_version=1,
                report={},
                provenance=provenance,
            )
        )


def _provenance(name: str, data: bytes, version: str = "1.0") -> dict[str, object]:
    return {
        "terms": {"version": version},
        "access_date": "2026-12-08",
        "sources": [
            {"name": name, "url": f"https://x/{name}", "sha256": hashlib.sha256(data).hexdigest()}
        ],
        "details": {},
    }


def test_manifest_from_records(tmp_path: Path) -> None:
    records = [
        _record(tmp_path, "TESTUSDT", "2024-01", _provenance("one.zip", ONE)),
        _record(tmp_path, "TESTUSDT", "2024-02", _provenance("two.zip", TWO)),
    ]
    built = manifest_from_records("test case study", records)
    files = tuple(f.model_copy(update={"url": f"https://x/{f.name}"}) for f in manifest().files)
    assert built == manifest().model_copy(update={"files": files})


def test_manifest_from_records_refuses_what_it_cannot_describe(tmp_path: Path) -> None:
    with pytest.raises(DataError, match="no dataset records"):
        manifest_from_records("t", [])
    bare = _record(tmp_path, "TESTUSDT", "2024-01", {})
    with pytest.raises(DataError, match="no provider provenance"):
        manifest_from_records("t", [bare])
    old = _record(tmp_path, "TESTUSDT", "2024-02", _provenance("a.zip", ONE, "0.9"))
    new = _record(tmp_path, "TESTUSDT", "2024-03", _provenance("b.zip", TWO))
    with pytest.raises(DataError, match="different terms"):
        manifest_from_records("t", [old, new])
