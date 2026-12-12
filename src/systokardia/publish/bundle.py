"""The static public bundle: ledger records, dataset provenance, manifest and notices (P1-38).

The bundle is an allowlist. It holds the hash-chained ledger records exactly as hashed, the
provenance of each dataset, a manifest of SHA-256 hashes and the attribution and notice files.
It never holds Parquet, raw files or any per-trade or per-bar series. The layout is described in
``docs/PUBLIC_BUNDLE.md``.

Each record file is the canonical JSON that its ``record_hash`` covers, byte for byte, with no
final newline. Every other JSON file is canonical JSON followed by one newline. Nothing in the
bundle depends on the clock: the only times in it come from the ledger.
"""

from __future__ import annotations

import getpass
import json
import platform
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from systokardia.core.errors import DataError
from systokardia.core.hashing import canonical_json, config_hash, sha256_hex
from systokardia.data.publication import (
    FOOTER,
    PUBLIC_PROVIDERS,
    check_exportable,
    is_synthetic,
)
from systokardia.ledger import GENESIS_HASH, ChainEntry, DatasetRecord, Ledger

SCHEMA_VERSION = 1
#: Cloudflare Pages free plan limits (ADR 0009 decision 1).
MAX_FILE_BYTES = 25 * 1024 * 1024
MAX_FILES = 20_000
MANIFEST = "manifest.json"
#: Blockers listed in one error message; the count of the rest is given.
_SHOWN_BLOCKERS = 10

_DRIVE_PATH = re.compile(r"(?<![A-Za-z])[A-Za-z]:[\\/]")
_UNC_PATH = re.compile(r"\\\\[^\\\s\"]")
_POSIX_HOME = re.compile(r"(?:^|[\s\"'=(:])/(?:home|Users|root|tmp|mnt|private|var/folders)/")


@dataclass(frozen=True)
class LocalIdentity:
    """Paths and names of this machine that must never appear in a public bundle."""

    paths: tuple[str, ...]
    names: tuple[str, ...]

    @classmethod
    def current(cls, *paths: Path) -> LocalIdentity:
        """The given paths, the home directory, and this user's and machine's names."""
        found = [str(p.resolve()) for p in (*paths, Path.home(), Path.cwd())]
        names: list[str] = []
        for read in (getpass.getuser, platform.node):
            try:
                names.append(read())
            except (OSError, KeyError):  # pragma: no cover - depends on the platform setup
                continue
        return cls(paths=tuple(found), names=tuple(names))

    def leaks(self, text: str) -> list[str]:
        """Return what in ``text`` looks like local information, empty if nothing does."""
        found: list[str] = []
        lowered = text.lower().replace("\\", "/")
        for path in self.paths:
            if len(path) > 3 and path.lower().replace("\\", "/") in lowered:
                found.append("a local path of this machine")
        for name in self.names:
            if len(name) >= 3 and re.search(
                rf"(?<![A-Za-z0-9]){re.escape(name)}(?![A-Za-z0-9])", text, re.IGNORECASE
            ):
                found.append("the user or machine name")
        if _DRIVE_PATH.search(text) or _UNC_PATH.search(text) or _POSIX_HOME.search(text):
            found.append("an absolute path")
        return found


@dataclass(frozen=True)
class BundleFile:
    """One file of the bundle, by its path inside the bundle."""

    path: str
    sha256: str
    size: int


@dataclass(frozen=True)
class BundleResult:
    """What ``export_static`` wrote."""

    out: Path
    files: tuple[BundleFile, ...]
    bundle_hash: str
    ledger_tip: str
    records: int
    datasets: int


def _strings(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, Mapping):
        for key, item in value.items():
            yield str(key)
            yield from _strings(item)
    elif isinstance(value, list | tuple):
        for item in value:
            yield from _strings(item)


def _label(entry: ChainEntry) -> str:
    return f"{entry.record_type} {entry.record_id} (chain position {entry.pos})"


def _blockers(
    entries: Sequence[ChainEntry], datasets: Mapping[str, DatasetRecord], identity: LocalIdentity
) -> list[str]:
    """Return every reason the chain cannot be published, one line each."""
    found: list[str] = []
    for entry in entries:
        label = _label(entry)
        if entry.record_type == "dataset":
            record = datasets[entry.record_id]
            if is_synthetic(record):
                found.append(
                    f"{label} is synthetic ({record.provider}/{record.symbol}/{record.dataset} "
                    f"{record.period})"
                )
            else:
                try:
                    check_exportable(record)
                except DataError as exc:
                    found.append(f"{label}: {exc}")
        if entry.record_type == "run" and entry.body.get("run_kind") == "known_answer":
            found.append(
                f"{label} is a known_answer run; simulation results are never published "
                "(ADR 0009 open point 1)"
            )
        for text in _strings(entry.body):
            leaks = identity.leaks(text)
            if leaks:
                found.append(f"{label} contains {leaks[0]}; this needs an owner decision")
                break
    return found


def _json_file(value: Any) -> bytes:
    return (canonical_json(value) + "\n").encode("ascii")


def _dataset_file(record: DatasetRecord) -> dict[str, Any]:
    """The provenance of one dataset: hashes, schema and terms, never values."""
    terms = record.provenance.get("terms", {})
    return {
        "dataset_id": record.dataset_id,
        "record_hash": record.record_hash,
        "provider": record.provider,
        "symbol": record.symbol,
        "dataset": record.dataset,
        "period": record.period,
        "source_hashes": record.source_hashes,
        "file_hash": record.file_hash,
        "content_hash": record.content_hash,
        "row_count": record.row_count,
        "table_schema": record.table_schema,
        "normalization_version": record.normalization_version,
        "terms": {"title": terms.get("title"), "version": terms.get("version")},
        "accessed_at": record.provenance.get("accessed_at"),
    }


def _attribution(providers: Sequence[str]) -> str:
    lines = ["# Attribution", ""]
    if not providers:
        lines += ["This bundle references no third-party data.", ""]
    for name in providers:
        entry = PUBLIC_PROVIDERS[name]
        lines += [f"## {entry.title}", ""]
        lines += [f"- {line}" for line in entry.attribution]
        lines.append("")
    lines += [FOOTER, ""]
    return "\n".join(lines)


def _notice() -> str:
    return "\n".join(
        [
            "# Notice",
            "",
            "This bundle is the public record of Systokardia, an auditable risk research lab.",
            "",
            "- Code: MIT License (see the repository).",
            "- Content derived from Binance Vision data: CC BY-NC-SA 4.0 (see ATTRIBUTION.md).",
            "- The ledger records are published as they were hashed. A matching hash chain shows "
            "that the published records are internally consistent and unchanged since they were "
            "written; it does not prove that the computations were run honestly.",
            "- Never published: raw data files, Parquet tables, trades, bar series, synthetic "
            "data and simulation results.",
            "",
            FOOTER,
            "",
        ]
    )


def build_bundle(ledger: Ledger, identity: LocalIdentity) -> tuple[dict[str, bytes], str, int]:
    """Build every bundle file in memory: path to bytes, the ledger tip and the record count.

    Raises:
        LedgerError: if the hash chain is broken.
        DataError: if any record may not be published, or a size limit is exceeded.
    """
    entries = ledger.chain_entries()
    datasets = {record.dataset_id: record for record in ledger.list_datasets()}
    blockers = _blockers(entries, datasets, identity)
    if blockers:
        shown = "\n  ".join(blockers[:_SHOWN_BLOCKERS])
        more = len(blockers) - _SHOWN_BLOCKERS
        extra = f"\n  and {more} more" if more > 0 else ""
        raise DataError(
            "nothing was exported; these ledger records may not be published:\n  "
            f"{shown}{extra}\nThe chain cannot be published with records left out. Keep "
            "synthetic data and known-answer runs in a separate data home (--home or "
            "SYSTOKARDIA_HOME), see docs/DEPLOY.md."
        )
    files: dict[str, bytes] = {}
    chain: list[dict[str, Any]] = []
    for entry in entries:
        name = f"ledger/records/{entry.pos:06d}-{entry.record_type}-{entry.record_id}.json"
        text = canonical_json(entry.body).encode("ascii")
        if sha256_hex(text) != entry.record_hash:  # pragma: no cover - chain_entries checked it
            raise DataError(f"{_label(entry)}: record text does not match its hash")
        files[name] = text
        chain.append(
            {
                "pos": entry.pos,
                "record_type": entry.record_type,
                "record_id": entry.record_id,
                "record_hash": entry.record_hash,
                "file": name,
            }
        )
    tip = entries[-1].record_hash if entries else GENESIS_HASH
    files["ledger/chain.json"] = _json_file(
        {"genesis_hash": GENESIS_HASH, "tip_hash": tip, "records": chain}
    )
    chained = [datasets[e.record_id] for e in entries if e.record_type == "dataset"]
    for record in chained:
        files[f"datasets/{record.dataset_id}.json"] = _json_file(_dataset_file(record))
    # results/: runs store a result hash and metrics, not result files, so there is nothing to
    # copy yet. Result JSON joins the bundle when run outputs are written (later items).
    files["ATTRIBUTION.md"] = _attribution(sorted({r.provider for r in chained})).encode("ascii")
    files["NOTICE.md"] = _notice().encode("ascii")
    as_of = entries[-1].body.get("created_at") if entries else None
    listing = [
        {"path": path, "sha256": sha256_hex(data), "bytes": len(data)}
        for path, data in sorted(files.items())
    ]
    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "ledger_tip": tip,
        "as_of": as_of,
        "files": listing,
    }
    manifest["bundle_hash"] = config_hash(manifest)
    files[MANIFEST] = _json_file(manifest)
    _check_limits(files)
    for path, data in files.items():
        if path.endswith(".md"):
            leaks = identity.leaks(data.decode("ascii"))
            if leaks:  # pragma: no cover - generated text holds no local values
                raise DataError(f"{path} contains {leaks[0]}")
    return files, tip, len(entries)


def _check_limits(files: Mapping[str, bytes]) -> None:
    if len(files) > MAX_FILES:
        raise DataError(f"the bundle has {len(files)} files; the site limit is {MAX_FILES}")
    for path, data in files.items():
        if len(data) > MAX_FILE_BYTES:
            raise DataError(
                f"{path} is {len(data)} bytes; the site limit is {MAX_FILE_BYTES} bytes per file"
            )


def export_static(ledger: Ledger, out: Path, identity: LocalIdentity) -> BundleResult:
    """Write the public bundle into ``out``, which must not exist or be empty.

    Raises:
        DataError: if ``out`` holds files, a record may not be published, or a limit is hit.
        LedgerError: if the hash chain is broken.
    """
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise DataError(f"{out} is not an empty directory; the export never overwrites files")
    files, tip, records = build_bundle(ledger, identity)
    for path, data in files.items():
        target = out / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    manifest = json.loads(files[MANIFEST])
    listed = [BundleFile(path, sha256_hex(data), len(data)) for path, data in sorted(files.items())]
    return BundleResult(
        out=out,
        files=tuple(listed),
        bundle_hash=str(manifest["bundle_hash"]),
        ledger_tip=tip,
        records=records,
        datasets=sum(1 for path in files if path.startswith("datasets/")),
    )
