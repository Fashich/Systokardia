"""Reproducibility manifests: source file names plus SHA-256 (ADR 0004 decision 4).

A manifest is committed for each case-study dataset. It holds hashes, not data. A reviewer
downloads the same files from the provider and checks them against the manifest, either in a
folder of their own or in the raw cache of a data home.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from systokardia.core.errors import DataError
from systokardia.core.hashing import file_hash
from systokardia.core.names import check_file_name
from systokardia.data.home import DataHome
from systokardia.ledger import DatasetRecord

MANIFEST_VERSION: Literal[1] = 1
CheckStatus = Literal["ok", "missing", "mismatch"]


class ManifestFile(BaseModel):
    """One source file: its name, where it came from, its SHA-256 and its place in the cache."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    url: str = Field(min_length=1)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    cache_path: str

    @field_validator("name")
    @classmethod
    def _safe_name(cls, value: str) -> str:
        try:
            return check_file_name(value)
        except DataError as exc:
            raise ValueError(f"name: {exc}") from exc

    @field_validator("cache_path")
    @classmethod
    def _safe_cache_path(cls, value: str) -> str:
        parts = PurePosixPath(value).parts
        if "\\" in value or value.startswith("/") or not parts:
            raise ValueError(f"cache_path {value!r} must be a relative path with '/'")
        for part in parts:
            try:
                check_file_name(part)
            except DataError as exc:
                raise ValueError(f"cache_path {value!r}: {exc}") from exc
        return value


class Manifest(BaseModel):
    """The source files of one case-study dataset."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    manifest_version: Literal[1] = MANIFEST_VERSION
    title: str = Field(min_length=1)
    provider: str = Field(min_length=1)
    dataset: str = Field(min_length=1)
    terms_version: str = Field(min_length=1)
    files: tuple[ManifestFile, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique(self) -> Self:
        names = [entry.name for entry in self.files]
        repeated = sorted({name for name in names if names.count(name) > 1})
        if repeated:
            raise ValueError(f"file names listed more than once: {', '.join(repeated)}")
        return self


def manifest_from_records(title: str, records: Iterable[DatasetRecord]) -> Manifest:
    """Build a manifest from dataset records that carry provider provenance.

    Raises:
        DataError: if there are no records, a record has no provenance, or the records come
            from different providers, datasets or terms versions.
    """
    chosen = list(records)
    if not chosen:
        raise DataError("no dataset records to build a manifest from")
    kinds = {(r.provider, r.dataset) for r in chosen}
    if len(kinds) > 1:
        raise DataError("a manifest covers one provider and one dataset")
    files: list[ManifestFile] = []
    versions: set[str] = set()
    for record in chosen:
        provenance = record.provenance
        if not provenance.get("sources"):
            raise DataError(
                f"dataset {record.dataset_id} has no provider provenance; fetch it with "
                "'data fetch' first"
            )
        versions.add(str(provenance["terms"]["version"]))
        for source in provenance["sources"]:
            files.append(
                ManifestFile(
                    name=source["name"],
                    url=source["url"],
                    sha256=source["sha256"],
                    cache_path=f"{record.provider}/{record.symbol}/{record.dataset}/{source['name']}",
                )
            )
    if len(versions) > 1:
        raise DataError(f"records were taken under different terms: {', '.join(sorted(versions))}")
    provider, dataset = kinds.pop()
    try:
        return Manifest(
            title=title,
            provider=provider,
            dataset=dataset,
            terms_version=versions.pop(),
            files=tuple(files),
        )
    except ValidationError as exc:
        raise DataError(f"cannot build the manifest: {exc}") from exc


def write_manifest(manifest: Manifest, path: Path) -> Path:
    """Write ``manifest`` as indented JSON. An existing file is never replaced.

    Raises:
        DataError: if ``path`` exists or cannot be written.
    """
    text = json.dumps(manifest.model_dump(mode="json"), indent=2) + "\n"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
    except FileExistsError as exc:
        raise DataError(f"{path} already exists; manifests are never replaced") from exc
    except OSError as exc:
        raise DataError(f"cannot write {path}: {exc}") from exc
    return path


def load_manifest(path: Path) -> Manifest:
    """Read and validate a manifest file.

    Raises:
        DataError: if the file cannot be read or is not a valid manifest.
    """
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise DataError(f"cannot read {path}: {exc}") from exc
    try:
        return Manifest.model_validate_json(text)
    except ValidationError as exc:
        raise DataError(f"{path.name} is not a valid manifest: {exc}") from exc


@dataclass(frozen=True)
class FileCheck:
    """The result of checking one manifest entry."""

    name: str
    path: Path
    status: CheckStatus
    expected: str
    actual: str | None


def verify_manifest(
    manifest: Manifest, *, directory: Path | None = None, home: DataHome | None = None
) -> list[FileCheck]:
    """Check every file of ``manifest`` in a download folder or in a home's raw cache.

    In ``directory`` files are looked up by name; in ``home`` by their cache path.

    Raises:
        DataError: unless exactly one of ``directory`` and ``home`` is given.
    """
    if directory is not None and home is None:
        folder = directory

        def locate(entry: ManifestFile) -> Path:
            return folder / entry.name

    elif home is not None and directory is None:
        raw = home.raw_dir

        def locate(entry: ManifestFile) -> Path:
            return raw.joinpath(*PurePosixPath(entry.cache_path).parts)

    else:
        raise DataError("give exactly one place to look: a directory or a data home")
    checks: list[FileCheck] = []
    for entry in manifest.files:
        path = locate(entry)
        if not path.is_file():
            checks.append(FileCheck(entry.name, path, "missing", entry.sha256, None))
            continue
        actual = file_hash(path)
        status: CheckStatus = "ok" if actual == entry.sha256 else "mismatch"
        checks.append(FileCheck(entry.name, path, status, entry.sha256, actual))
    return checks
