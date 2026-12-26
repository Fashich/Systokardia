"""A small public bundle with one record of every type, for the Python and JavaScript verifiers.

The committed bundle in ``site/bundle`` holds only the record types the real ledger has at the
time. This one always holds a dataset, a selftest run, a family and a registration, built from
test values only. ``web/test/verify.test.ts`` reads ``tests/vectors/bundle_every_type.json``, a
JSON object from bundle path to file text; a test checks that the file is current. Write it with:
uv run python tests/bundle_fixture.py
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from systokardia.core.selftest import SELFTEST_SEED, report_dict, run_selftest
from systokardia.ledger import DatasetInput, Ledger, RegistrationInput, RunInput
from systokardia.publish import LocalIdentity, build_bundle

HERE = Path(__file__).resolve().parent
TARGET = HERE / "vectors" / "bundle_every_type.json"
REGISTRATION = HERE / "fixtures" / "registration_sample.json"
NOW = datetime(2026, 12, 26, 8, 0, 0, tzinfo=UTC)


def build_files() -> dict[str, str]:
    """The bundle files by path, exported from an in-memory ledger at a fixed time."""
    checks = run_selftest()
    with Ledger(":memory:") as ledger:
        ledger.record_dataset(
            DatasetInput.model_validate(
                {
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
                    "report": {"rows": 3},
                    "provenance": {
                        "accessed_at": "2026-12-26T08:00:00Z",
                        "terms": {"title": "Test terms", "version": "1.0"},
                        "sources": [],
                    },
                }
            ),
            now=NOW,
        )
        ledger.append(
            RunInput(
                kind="selftest",
                run_kind="selftest",
                config={"checks": [check.name for check in checks]},
                seed=SELFTEST_SEED,
                result=report_dict(checks),
                metrics={"checks": len(checks), "failed": 0},
            ),
            now=NOW,
            code_version="test",
        )
        text = REGISTRATION.read_text(encoding="utf-8")
        ledger.register(RegistrationInput.model_validate_json(text), now=NOW)
        files, _, _ = build_bundle(ledger, LocalIdentity(paths=(), names=()))
    return {path: data.decode("utf-8") for path, data in files.items()}


def render() -> str:
    """The fixture file content: indented ASCII JSON ending in a newline."""
    return json.dumps(build_files(), indent=2, ensure_ascii=True) + "\n"


if __name__ == "__main__":
    TARGET.write_text(render(), encoding="utf-8", newline="\n")
