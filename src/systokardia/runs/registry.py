"""Runners: the functions that can compute a recorded run again from its inputs.

A runner gets the stored config, the seed and the datasets the run read, and returns the result
and metrics. Only run kinds with a registered runner can be re-executed by ``ledger verify``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from systokardia.core.errors import ConfigError
from systokardia.core.selftest import SELFTEST_SEED, report_dict, run_selftest
from systokardia.ledger import DatasetRecord
from systokardia.ledger.models import Metric


@dataclass(frozen=True)
class LocalDataset:
    """A dataset a run read, found in the local cache with a matching file hash."""

    record: DatasetRecord
    path: Path


@dataclass(frozen=True)
class RunContext:
    """What a runner gets: the stored config, the seed and the datasets the run read."""

    config: Any
    seed: int
    datasets: tuple[LocalDataset, ...]


@dataclass(frozen=True)
class RunOutput:
    """What a runner returns. The result is hashed; metrics are compared one by one."""

    result: Any
    metrics: dict[str, Metric] = field(default_factory=dict)


Runner = Callable[[RunContext], RunOutput]


class RunnerRegistry:
    """Runners by run ``kind`` (the computation, such as ``selftest``)."""

    def __init__(self) -> None:
        self._entries: dict[str, tuple[Runner, bool]] = {}

    def register(self, kind: str, runner: Runner, *, reads_data: bool = False) -> None:
        """Register ``runner`` for ``kind``. ``reads_data`` means it needs the run's datasets.

        Raises:
            ConfigError: if the kind is empty or already has a runner.
        """
        if not kind:
            raise ConfigError("a runner needs a non-empty kind")
        if kind in self._entries:
            raise ConfigError(f"a runner for kind {kind} is already registered")
        self._entries[kind] = (runner, reads_data)

    def get(self, kind: str) -> tuple[Runner, bool] | None:
        """The runner for ``kind`` and whether it reads data, or None."""
        return self._entries.get(kind)

    def kinds(self) -> tuple[str, ...]:
        """Registered kinds, sorted."""
        return tuple(sorted(self._entries))


def selftest_runner(context: RunContext) -> RunOutput:
    """Run the selftest checks named in the config, as the ``selftest`` command does.

    Raises:
        ConfigError: if the seed is not the selftest seed, or a check name is unknown.
    """
    if context.seed != SELFTEST_SEED:
        raise ConfigError(f"selftest runs use seed {SELFTEST_SEED}, the record has {context.seed}")
    names = context.config.get("checks") if isinstance(context.config, dict) else None
    if not isinstance(names, list) or not all(isinstance(name, str) for name in names):
        raise ConfigError("a selftest config is {'checks': [<check name>, ...]}")
    results = run_selftest(names)
    return RunOutput(
        result=report_dict(results),
        metrics={"checks": len(results), "failed": sum(not r.passed for r in results)},
    )


def default_runners() -> RunnerRegistry:
    """The runners for every run kind that can be re-executed today."""
    # Imported here: both modules build on the types defined above.
    from systokardia.runs.known_answers import ZERO_EDGE_KIND, zero_edge_runner
    from systokardia.runs.validation_checks import VALIDATION_RUNNERS

    registry = RunnerRegistry()
    registry.register("selftest", selftest_runner)
    registry.register(ZERO_EDGE_KIND, zero_edge_runner)
    for kind, runner in VALIDATION_RUNNERS.items():
        registry.register(kind, runner)
    return registry


DEFAULT_RUNNERS = default_runners()
