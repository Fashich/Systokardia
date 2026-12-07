"""The data home: where the ledger, raw downloads, Parquet cache and results live (ADR 0007).

Layout::

    <home>/
      ledger.sqlite
      raw/<provider>/<symbol>/<dataset>/<file as downloaded>
      parquet/<provider>/<symbol>/<dataset>/<yyyy-mm>.parquet
      results/

The home is resolved from an explicit path, then the ``SYSTOKARDIA_HOME`` environment variable,
then the per-user platform data directory. It is never inside a git work tree.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from systokardia.core.errors import DataError
from systokardia.core.names import check_file_name, check_name, check_period

HOME_ENV = "SYSTOKARDIA_HOME"
APP_DIR = "Systokardia"
PARQUET_SUFFIX = ".parquet"


def default_home(platform: str = sys.platform, env: Mapping[str, str] | None = None) -> Path:
    """Return the per-user data directory for this platform, with ``Systokardia`` appended."""
    env = os.environ if env is None else env
    if platform == "win32":
        base = env.get("LOCALAPPDATA") or "~/AppData/Local"
    elif platform == "darwin":
        base = "~/Library/Application Support"
    else:
        base = env.get("XDG_DATA_HOME") or "~/.local/share"
    return Path(base).expanduser() / APP_DIR


def _check_home(path: Path) -> Path:
    root = path.expanduser().resolve()
    if root.exists() and not root.is_dir():
        raise DataError(f"data home {root} is not a directory")
    for parent in (root, *root.parents):
        if (parent / ".git").exists():
            raise DataError(
                f"data home {root} is inside a git work tree ({parent}); choose a folder "
                f"outside the repository, for example with {HOME_ENV}"
            )
    return root


@dataclass(frozen=True)
class ParquetFile:
    """One cached Parquet file, identified by its place in the layout."""

    provider: str
    symbol: str
    dataset: str
    period: str
    path: Path


@dataclass(frozen=True)
class DataHome:
    """A validated data home. Build it with :meth:`resolve`."""

    root: Path

    @classmethod
    def resolve(
        cls, explicit: Path | str | None = None, env: Mapping[str, str] | None = None
    ) -> DataHome:
        """Resolve and validate the home: ``explicit``, then ``SYSTOKARDIA_HOME``, then default.

        Raises:
            DataError: if the path is a file or lies inside a git work tree.
        """
        env = os.environ if env is None else env
        if explicit is not None:
            chosen = Path(explicit)
        elif env.get(HOME_ENV):
            chosen = Path(env[HOME_ENV])
        else:
            chosen = default_home()
        return cls(_check_home(chosen))

    @property
    def ledger_path(self) -> Path:
        """The ledger file inside the home."""
        return self.root / "ledger.sqlite"

    @property
    def raw_dir(self) -> Path:
        """Downloaded source files, exactly as received."""
        return self.root / "raw"

    @property
    def parquet_dir(self) -> Path:
        """The Parquet cache."""
        return self.root / "parquet"

    @property
    def results_dir(self) -> Path:
        """Run outputs, addressed by run id."""
        return self.root / "results"

    def ensure(self) -> None:
        """Create the home and its folders if they do not exist."""
        for directory in (self.raw_dir, self.parquet_dir, self.results_dir):
            directory.mkdir(parents=True, exist_ok=True)

    def dataset_dir(self, provider: str, symbol: str, dataset: str) -> Path:
        """Folder of one dataset. Every name is validated."""
        return (
            self.parquet_dir
            / check_name("provider", provider)
            / check_name("symbol", symbol)
            / check_name("dataset", dataset)
        )

    def raw_path(self, provider: str, symbol: str, dataset: str, filename: str) -> Path:
        """Path of one downloaded source file. Every part is validated."""
        return (
            self.raw_dir
            / check_name("provider", provider)
            / check_name("symbol", symbol)
            / check_name("dataset", dataset)
            / check_file_name(filename)
        )

    def parquet_path(self, provider: str, symbol: str, dataset: str, period: str) -> Path:
        """Path of one monthly Parquet file. Every part is validated."""
        directory = self.dataset_dir(provider, symbol, dataset)
        return directory / f"{check_period(period)}{PARQUET_SUFFIX}"

    def list_parquet(self) -> list[ParquetFile]:
        """Every well-formed Parquet file in the cache, sorted. Anything else is ignored."""
        found: list[ParquetFile] = []
        for path in self.parquet_dir.glob(f"*/*/*/*{PARQUET_SUFFIX}"):
            provider, symbol, dataset = path.parent.parts[-3:]
            try:
                expected = self.parquet_path(provider, symbol, dataset, path.stem)
            except DataError:
                continue
            if expected == path and path.is_file():
                found.append(ParquetFile(provider, symbol, dataset, path.stem, path))
        return sorted(found, key=lambda f: (f.provider, f.symbol, f.dataset, f.period))

    def dataset_files(self, provider: str, symbol: str, dataset: str) -> list[Path]:
        """Parquet files of one dataset, oldest period first."""
        directory = self.dataset_dir(provider, symbol, dataset)
        return [f.path for f in self.list_parquet() if f.path.parent == directory]
