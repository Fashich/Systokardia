"""Tests for bundle verification, site assembly and the deploy workflow (P1-39, P1-40).

Bundles here are exported from test ledgers built from test values. The committed bundle in
site/bundle is checked as it is. The static side of the site is the web app build (web/dist);
these tests use a small stand-in directory, because the Python job does not run Node.
"""

from __future__ import annotations

import importlib.util
import json
import re
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from systokardia.cli.app import app
from systokardia.core import DataError
from systokardia.core.hashing import config_hash
from systokardia.ledger import DatasetInput, Ledger, RunInput
from systokardia.publish import LocalIdentity, assemble_site, export_static, verify_bundle
from systokardia.publish import bundle as bundle_module

ROOT = Path(__file__).resolve().parent.parent
WORKFLOW = ROOT / ".github" / "workflows" / "pages-deploy.yml"
WEB = ROOT / "web"
COMMITTED = ROOT / "site" / "bundle"
NOW = datetime(2026, 12, 19, 8, 0, 0, tzinfo=UTC)
NOBODY = LocalIdentity(paths=(), names=())


def dataset_input(**overrides: Any) -> DatasetInput:
    """A dataset record built from test values only."""
    values: dict[str, Any] = {
        "provider": "binance-vision",
        "symbol": "TESTSYM",
        "dataset": "aggtrades",
        "period": "2024-06",
        "file_hash": "aa" * 32,
        "content_hash": "bb" * 32,
        "row_count": 3,
        "table_schema": {"name": "test", "columns": []},
        "normalization_version": 1,
        "report": {"rows": 3},
    }
    values.update(overrides)
    return DatasetInput.model_validate(values)


@pytest.fixture
def bundle(tmp_path: Path) -> Path:
    with Ledger(tmp_path / "ledger.sqlite") as ledger:
        ledger.record_dataset(dataset_input(), now=NOW)
        ledger.append(
            RunInput(kind="selftest", run_kind="selftest", config={}, seed=1, result={}),
            now=NOW,
            code_version="test",
        )
        ledger.record_dataset(dataset_input(period="2024-07"), now=NOW)
        export_static(ledger, tmp_path / "bundle", NOBODY)
    return tmp_path / "bundle"


@pytest.fixture
def static(tmp_path: Path) -> Path:
    """A stand-in for the web app build: a page, the real _headers file and one asset."""
    root = tmp_path / "static"
    (root / "assets").mkdir(parents=True)
    (root / "index.html").write_text("<!DOCTYPE html><title>test</title>\n", encoding="utf-8")
    shutil.copyfile(WEB / "public" / "_headers", root / "_headers")
    (root / "assets" / "app.js").write_text("export {};\n", encoding="utf-8")
    return root


def rewrite_manifest(root: Path, change: Any) -> None:
    """Apply ``change`` to the manifest and re-seal its bundle hash, as a forger would."""
    path = root / "manifest.json"
    manifest = json.loads(path.read_text("ascii"))
    change(manifest)
    manifest.pop("bundle_hash")
    manifest["bundle_hash"] = config_hash(manifest)
    path.write_text(json.dumps(manifest), encoding="ascii")


def relist(root: Path) -> None:
    """Rebuild the manifest file list from the files on disk."""
    from systokardia.core.hashing import sha256_hex

    files = sorted(
        p.relative_to(root).as_posix()
        for p in root.rglob("*")
        if p.is_file() and p.name != "manifest.json"
    )

    def change(manifest: dict[str, Any]) -> None:
        manifest["files"] = [
            {
                "path": f,
                "sha256": sha256_hex((root / f).read_bytes()),
                "bytes": (root / f).stat().st_size,
            }
            for f in files
        ]

    rewrite_manifest(root, change)


# ---------------------------------------------------------------- verify_bundle


def test_an_exported_bundle_verifies(bundle: Path) -> None:
    check = verify_bundle(bundle)
    assert (check.files, check.records) == (9, 3)
    manifest = json.loads((bundle / "manifest.json").read_text("ascii"))
    assert check.ledger_tip == manifest["ledger_tip"]
    assert check.bundle_hash == manifest["bundle_hash"]


def test_committed_bundle_verifies() -> None:
    if not COMMITTED.is_dir():  # pragma: no cover - the bundle is committed
        pytest.skip("site/bundle is not exported yet")
    verify_bundle(COMMITTED)


def test_missing_manifest(tmp_path: Path) -> None:
    with pytest.raises(DataError, match="export the bundle first"):
        verify_bundle(tmp_path)


def test_unreadable_manifest(bundle: Path) -> None:
    (bundle / "manifest.json").write_text("{", encoding="ascii")
    with pytest.raises(DataError, match=r"cannot read manifest\.json"):
        verify_bundle(bundle)


def test_changed_file_is_caught(bundle: Path) -> None:
    path = bundle / "NOTICE.md"
    path.write_bytes(path.read_bytes() + b"x")
    with pytest.raises(DataError, match=r"NOTICE\.md does not match its hash"):
        verify_bundle(bundle)


def test_edited_manifest_without_reseal_is_caught(bundle: Path) -> None:
    path = bundle / "manifest.json"
    manifest = json.loads(path.read_text("ascii"))
    manifest["as_of"] = "2030-01-01T00:00:00Z"
    path.write_text(json.dumps(manifest), encoding="ascii")
    with pytest.raises(DataError, match="bundle hash does not match"):
        verify_bundle(bundle)


def test_unsupported_schema(bundle: Path) -> None:
    rewrite_manifest(bundle, lambda m: m.update(schema_version=99))
    with pytest.raises(DataError, match="unsupported bundle schema"):
        verify_bundle(bundle)


def test_unlisted_file_is_caught(bundle: Path) -> None:
    (bundle / "datasets" / "ds-20261219-0009.json").write_text("{}", encoding="ascii")
    with pytest.raises(DataError, match=r"not listed in manifest\.json"):
        verify_bundle(bundle)


def test_missing_listed_file_is_caught(bundle: Path) -> None:
    (bundle / "datasets" / "ds-20261219-0001.json").unlink()
    with pytest.raises(DataError, match=r"listed in manifest\.json but missing"):
        verify_bundle(bundle)


@pytest.mark.parametrize(
    "name", ["data/trades.parquet", "raw/x.zip", "datasets/values.csv", "results/x.json"]
)
def test_files_outside_the_allowlist_are_refused(bundle: Path, name: str) -> None:
    target = bundle / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b"x")
    relist(bundle)
    with pytest.raises(DataError, match="not a file type the bundle may hold"):
        verify_bundle(bundle)


def test_oversized_file_is_refused(bundle: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bundle_module, "MAX_FILE_BYTES", 10)
    with pytest.raises(DataError, match="larger than the site limit"):
        verify_bundle(bundle)


def test_changed_record_is_caught_even_if_relisted(bundle: Path) -> None:
    record = next((bundle / "ledger" / "records").glob("000002-*"))
    record.write_bytes(record.read_bytes().replace(b'"seed":1', b'"seed":2'))
    relist(bundle)
    with pytest.raises(DataError, match="does not match its record hash"):
        verify_bundle(bundle)


def test_reordered_chain_is_caught(bundle: Path) -> None:
    path = bundle / "ledger" / "chain.json"
    chain = json.loads(path.read_text("ascii"))
    chain["records"].reverse()
    path.write_text(json.dumps(chain), encoding="ascii")
    relist(bundle)
    with pytest.raises(DataError, match="does not link to the record before it"):
        verify_bundle(bundle)


def test_wrong_tip_is_caught(bundle: Path) -> None:
    rewrite_manifest(bundle, lambda m: m.update(ledger_tip="0" * 64))
    with pytest.raises(DataError, match="chain tip"):
        verify_bundle(bundle)


# ---------------------------------------------------------------- assemble_site


def test_site_holds_the_static_pages_and_the_bundle(
    static: Path, bundle: Path, tmp_path: Path
) -> None:
    count = assemble_site(static, bundle, tmp_path / "dist")
    files = sorted(p.relative_to(tmp_path / "dist").as_posix() for p in tmp_path.glob("dist/**/*"))
    files = [f for f in files if (tmp_path / "dist" / f).is_file()]
    assert count == len(files) == 12
    assert {"index.html", "_headers", "assets/app.js", "bundle/manifest.json"} <= set(files)
    verify_bundle(tmp_path / "dist" / "bundle")


def test_site_refuses_a_bad_bundle(static: Path, bundle: Path, tmp_path: Path) -> None:
    (bundle / "NOTICE.md").write_bytes(b"changed")
    with pytest.raises(DataError, match="does not match its hash"):
        assemble_site(static, bundle, tmp_path / "dist")
    assert not (tmp_path / "dist").exists()


def test_site_refuses_a_busy_out_dir(static: Path, bundle: Path, tmp_path: Path) -> None:
    (tmp_path / "dist").mkdir()
    (tmp_path / "dist" / "old.html").write_text("x")
    with pytest.raises(DataError, match="not an empty directory"):
        assemble_site(static, bundle, tmp_path / "dist")


def test_static_may_not_shadow_the_bundle(static: Path, bundle: Path, tmp_path: Path) -> None:
    (static / "bundle").mkdir()
    (static / "bundle" / "manifest.json").write_text("{}")
    with pytest.raises(DataError, match="may not hold a 'bundle' entry"):
        assemble_site(static, bundle, tmp_path / "dist")


def test_site_limits(
    static: Path, bundle: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(bundle_module, "MAX_FILES", 5)
    with pytest.raises(DataError, match="the limit is 5"):
        assemble_site(static, bundle, tmp_path / "a")
    monkeypatch.setattr(bundle_module, "MAX_FILES", 20_000)
    (static / "big.bin").write_bytes(b"x" * 2000)
    monkeypatch.setattr(bundle_module, "MAX_FILE_BYTES", 1500)
    with pytest.raises(DataError, match=r"big\.bin is larger than the site limit"):
        assemble_site(static, bundle, tmp_path / "b")


# ---------------------------------------------------------------- CLI and script


def test_cli_verify_static(bundle: Path) -> None:
    runner = CliRunner()
    good = runner.invoke(app, ["verify-static", str(bundle)])
    assert good.exit_code == 0, good.output
    assert "bundle ok: 9 files, 3 records" in good.output
    (bundle / "NOTICE.md").write_bytes(b"changed")
    bad = runner.invoke(app, ["verify-static", str(bundle)])
    assert bad.exit_code == 1
    assert "does not match its hash" in bad.output


def _build_site_main() -> Any:
    spec = importlib.util.spec_from_file_location("build_site", ROOT / "scripts" / "build_site.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.main


def test_build_site_script(
    static: Path,
    bundle: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    main = _build_site_main()
    args = ["build_site.py", "--static", str(static), "--bundle", str(bundle)]
    args += ["--out", str(tmp_path / "dist")]
    monkeypatch.setattr(sys, "argv", args)
    assert main() == 0
    assert "wrote 12 files" in capsys.readouterr().out
    monkeypatch.setattr(sys, "argv", [*args[:-1], str(tmp_path / "dist")])
    assert main() == 1
    assert "not an empty directory" in capsys.readouterr().err


# ---------------------------------------------------------------- workflow and static files


def test_workflow_never_runs_on_pull_requests() -> None:
    text = WORKFLOW.read_text(encoding="utf-8")
    trigger = text.split("\nconcurrency:")[0]
    assert "pull_request" not in trigger
    assert 'tags: ["v*"]' in trigger
    assert "workflow_dispatch:" in trigger
    assert "dry_run:" in trigger


def test_workflow_permissions_are_read_only() -> None:
    text = WORKFLOW.read_text(encoding="utf-8")
    assert "\npermissions:\n  contents: read\n" in text
    assert text.count("permissions:") == 1
    assert "write" not in text.split("\njobs:")[0]


def test_workflow_actions_are_pinned_by_commit() -> None:
    uses = re.findall(r"uses: (\S+)(.*)", WORKFLOW.read_text(encoding="utf-8"))
    assert len(uses) == 6
    for action, comment in uses:
        assert re.fullmatch(r"[\w.-]+/[\w.-]+@[0-9a-f]{40}", action), action
        assert re.fullmatch(r" # v\d+\.\d+\.\d+", comment), comment


def test_workflow_skips_without_secrets_and_never_prints_them() -> None:
    text = WORKFLOW.read_text(encoding="utf-8")
    assert "Deploy skipped" in text
    assert "steps.settings.outputs.ready == 'true'" in text
    for line in text.splitlines():
        if "echo" in line:
            assert "secrets." not in line
            assert "$HAS_SECRETS" not in line or "[" in line
    assert "pages deploy dist" in text
    assert "verify-static site/bundle" in text


def test_workflow_builds_the_web_app_before_assembling() -> None:
    text = WORKFLOW.read_text(encoding="utf-8")
    web = text.index("npm run check")
    assert text.index("npm ci") < web < text.index("scripts/build_site.py")
    assert "node-version-file: web/.nvmrc" in text


def test_headers_are_strict() -> None:
    headers = (WEB / "public" / "_headers").read_text(encoding="utf-8")
    assert headers.startswith("/*\n")
    assert "default-src 'self'" in headers
    assert "frame-ancestors 'none'" in headers
    assert "unsafe-inline" not in headers
    assert "X-Content-Type-Options: nosniff" in headers
    assert "Referrer-Policy: no-referrer" in headers
    assert "Permissions-Policy: " in headers


def test_web_page_loads_only_its_own_files() -> None:
    page = (WEB / "index.html").read_text(encoding="utf-8")
    assert "Research tool. Not investment or medical advice. No order execution." in page
    assert "<style" not in page
    assert "style=" not in page
    scripts = re.findall(r"<script([^>]*)>(.*?)</script>", page, re.DOTALL)
    assert scripts
    for attributes, body in scripts:
        assert 'src="' in attributes
        assert not body.strip()
    assert not re.findall(r'(?:href|src)="(?:https?:)?//', page)
