"""Verify a committed public bundle and assemble the static site around it (P1-39).

The owner exports the bundle locally into ``site/bundle/`` and commits it, because CI has no
ledger. CI then checks the bundle with ``verify_bundle`` before ``assemble_site`` copies the
static pages and the bundle into one directory for Cloudflare Pages. Layout of the bundle:
``docs/PUBLIC_BUNDLE.md``.
"""

from __future__ import annotations

import json
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from systokardia.core.errors import DataError
from systokardia.core.hashing import config_hash, sha256_hex
from systokardia.ledger import GENESIS_HASH
from systokardia.publish import bundle as bundle_module

#: The only paths a bundle may hold, besides ``manifest.json``.
_ALLOWED = re.compile(
    r"^(ATTRIBUTION\.md|NOTICE\.md|ledger/chain\.json"
    r"|ledger/records/\d{6}-[a-z]+-[A-Za-z0-9-]+\.json|datasets/ds-[0-9]{8}-[0-9]{4}\.json)$"
)
#: Where the bundle sits inside the assembled site.
BUNDLE_DIR = "bundle"


@dataclass(frozen=True)
class BundleCheck:
    """What ``verify_bundle`` confirmed."""

    files: int
    records: int
    ledger_tip: str
    bundle_hash: str


def _files(root: Path) -> dict[str, Path]:
    return {p.relative_to(root).as_posix(): p for p in sorted(root.rglob("*")) if p.is_file()}


def _load(path: Path) -> Any:
    try:
        return json.loads(path.read_bytes())
    except (OSError, ValueError) as exc:
        raise DataError(f"cannot read {path.name}: {exc}") from exc


def verify_bundle(root: Path) -> BundleCheck:
    """Check a bundle directory: allowlist, manifest hashes, bundle hash and the hash chain.

    Raises:
        DataError: on the first problem found, naming the file.
    """
    if not (root / bundle_module.MANIFEST).is_file():
        raise DataError(f"{root} has no {bundle_module.MANIFEST}; export the bundle first")
    manifest = _load(root / bundle_module.MANIFEST)
    if manifest.get("schema_version") != bundle_module.SCHEMA_VERSION:
        raise DataError(f"unsupported bundle schema {manifest.get('schema_version')!r}")
    body = {key: value for key, value in manifest.items() if key != "bundle_hash"}
    if config_hash(body) != manifest.get("bundle_hash"):
        raise DataError("manifest.json: bundle hash does not match the manifest")
    present = _files(root)
    present.pop(bundle_module.MANIFEST)
    listed = {entry["path"]: entry for entry in manifest["files"]}
    for path in sorted(set(present) | set(listed)):
        if not _ALLOWED.match(path):
            raise DataError(f"{path} is not a file type the bundle may hold")
        if path not in listed:
            raise DataError(f"{path} is not listed in manifest.json")
        if path not in present:
            raise DataError(f"{path} is listed in manifest.json but missing")
        data = present[path].read_bytes()
        if len(data) > bundle_module.MAX_FILE_BYTES:
            raise DataError(f"{path} is larger than the site limit per file")
        if (sha256_hex(data), len(data)) != (listed[path]["sha256"], listed[path]["bytes"]):
            raise DataError(f"{path} does not match its hash in manifest.json")
    chain = _load(root / "ledger" / "chain.json")
    previous = GENESIS_HASH
    for entry in chain["records"]:
        data = present[entry["file"]].read_bytes()
        if sha256_hex(data) != entry["record_hash"]:
            raise DataError(f"{entry['file']} does not match its record hash")
        if json.loads(data).get("prev_hash") != previous:
            raise DataError(f"{entry['file']} does not link to the record before it")
        previous = entry["record_hash"]
    if not chain["tip_hash"] == manifest["ledger_tip"] == previous:
        raise DataError("the chain tip does not match the last record")
    return BundleCheck(
        files=len(present) + 1,
        records=len(chain["records"]),
        ledger_tip=previous,
        bundle_hash=str(manifest["bundle_hash"]),
    )


def assemble_site(static: Path, bundle: Path, out: Path) -> int:
    """Verify ``bundle``, then copy the static pages and the bundle (under ``bundle/``) to ``out``.

    Returns the number of files written.

    Raises:
        DataError: if the bundle does not verify, ``out`` holds files, a static file collides
            with the bundle directory, or a site limit is exceeded.
    """
    verify_bundle(bundle)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise DataError(f"{out} is not an empty directory; the build never overwrites files")
    pages = _files(static)
    if any(path.split("/")[0] == BUNDLE_DIR for path in pages):
        raise DataError(f"{static} may not hold a '{BUNDLE_DIR}' entry; it is the bundle's place")
    copies = dict(pages)
    copies.update({f"{BUNDLE_DIR}/{path}": source for path, source in _files(bundle).items()})
    if len(copies) > bundle_module.MAX_FILES:
        raise DataError(f"the site has {len(copies)} files; the limit is {bundle_module.MAX_FILES}")
    for path, source in copies.items():
        if source.stat().st_size > bundle_module.MAX_FILE_BYTES:
            raise DataError(f"{path} is larger than the site limit per file")
        target = out / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    return len(copies)
