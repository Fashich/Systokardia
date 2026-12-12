"""Known-answer checks of the parts every result depends on.

A failing check means the environment cannot reproduce results, so nothing computed in it
should be trusted. The expected values below were produced once and are pinned on purpose.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from typing import Any

from systokardia.core.errors import ConfigError
from systokardia.core.hashing import canonical_json, config_hash, sha256_hex
from systokardia.core.rng import RunRng

SELFTEST_SEED = 20261207

_SHA256_ABC = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
_CANONICAL_DOC: dict[str, Any] = {"b": [1, 2.5, None], "a": "é"}
_CANONICAL_TEXT = '{"a":"\\u00e9","b":[1,2.5,null]}'
_CANONICAL_HASH = "84afbf1d4853005f9dd0c81cb1819b53ce86978340764c062160f6e8356665de"
_PCG64_RAW = [
    824628109102526324,
    2154784386718924357,
    9137140319824076493,
    8879680479720437289,
]


@dataclass(frozen=True)
class CheckResult:
    """Outcome of one known-answer check."""

    name: str
    passed: bool
    detail: str


def _check_sha256() -> tuple[bool, str]:
    got = sha256_hex(b"abc")
    return got == _SHA256_ABC, f"sha256('abc') = {got[:12]}"


def _check_canonical_json() -> tuple[bool, str]:
    text = canonical_json(_CANONICAL_DOC)
    digest = config_hash(_CANONICAL_DOC)
    ok = text == _CANONICAL_TEXT and digest == _CANONICAL_HASH
    return ok, f"canonical form hashes to {digest[:12]}"


def _check_rng_stream() -> tuple[bool, str]:
    raw = [int(v) for v in RunRng(SELFTEST_SEED).generator("selftest").bit_generator.random_raw(4)]
    return raw == _PCG64_RAW, f"first raw word {raw[0]}"


def _check_rng_independence() -> tuple[bool, str]:
    rng = RunRng(SELFTEST_SEED)
    a = rng.generator("a").random(4).tolist()
    again = rng.generator("a").random(4).tolist()
    b = rng.generator("b").random(4).tolist()
    return a == again and a != b, "same name repeats, different names differ"


CHECKS: tuple[tuple[str, Callable[[], tuple[bool, str]]], ...] = (
    ("sha256-known-answer", _check_sha256),
    ("canonical-json-known-answer", _check_canonical_json),
    ("rng-stream-known-answer", _check_rng_stream),
    ("rng-stream-independence", _check_rng_independence),
)


def run_selftest(names: Sequence[str] | None = None) -> list[CheckResult]:
    """Run every check, or the checks named, in the order given.

    A check that raises is reported as failed, never propagated.

    Raises:
        ConfigError: if a name is not a known check.
    """
    known = dict(CHECKS)
    if names is None:
        selected = list(CHECKS)
    else:
        unknown = [name for name in names if name not in known]
        if unknown:
            raise ConfigError(f"unknown selftest check {', '.join(unknown)}")
        selected = [(name, known[name]) for name in names]
    results: list[CheckResult] = []
    for name, check in selected:
        try:
            passed, detail = check()
        except Exception as exc:  # any failure must surface as a failed check
            passed, detail = False, f"raised {type(exc).__name__}: {exc}"
        results.append(CheckResult(name=name, passed=passed, detail=detail))
    return results


def report_dict(results: list[CheckResult]) -> dict[str, Any]:
    """JSON-ready form of a selftest run, used both for display and for the ledger."""
    return {
        "passed": all(r.passed for r in results),
        "checks": [asdict(r) for r in results],
    }
