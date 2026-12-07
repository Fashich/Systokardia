"""Command-line front end. A thin layer over the core: no business logic lives here."""

from __future__ import annotations

import functools
import json
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Any

import typer
from rich import box
from rich.console import Console
from rich.table import Table

from systokardia import __version__
from systokardia.core import LedgerError, SystokardiaError, run_selftest, short_hash
from systokardia.core.selftest import SELFTEST_SEED, report_dict
from systokardia.data import inspect_aggtrades
from systokardia.ledger import Ledger, RunInput, RunRecord

DEFAULT_LEDGER = Path(".systokardia") / "ledger.sqlite3"

app = typer.Typer(
    name="systokardia",
    help="Auditable risk research lab: market ECG analysis, validation, and a run ledger.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
)
ledger_app = typer.Typer(help="Inspect the run ledger.", no_args_is_help=True)
data_app = typer.Typer(help="Inspect datasets.", no_args_is_help=True)
app.add_typer(ledger_app, name="ledger")
app.add_typer(data_app, name="data")

LedgerPath = Annotated[
    Path,
    typer.Option(
        "--ledger",
        envvar="SYSTOKARDIA_LEDGER",
        dir_okay=False,
        help="Ledger file.",
    ),
]
AsJson = Annotated[bool, typer.Option("--json", help="Print machine-readable JSON.")]


def _console() -> Console:
    return Console(highlight=False)


def handle_errors[**P](func: Callable[P, None]) -> Callable[P, None]:
    """Turn expected errors into a one-line message and exit code 1."""

    @functools.wraps(func)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> None:
        try:
            func(*args, **kwargs)
        except SystokardiaError as exc:
            typer.echo(f"error: {exc}", err=True)
            raise typer.Exit(code=1) from exc

    return wrapper


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"systokardia {__version__}")
        raise typer.Exit()


@app.callback()
def root(
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            "-V",
            callback=_version_callback,
            is_eager=True,
            help="Show the version and exit.",
        ),
    ] = False,
) -> None:
    """Auditable risk research lab."""


def _open_existing(path: Path) -> Ledger:
    if not path.is_file():
        raise LedgerError(f"no ledger at {path}")
    return Ledger(path)


def _record_dict(record: RunRecord) -> dict[str, Any]:
    return record.model_dump()


@ledger_app.command("ls")
@ledger_app.command("list", hidden=True)
@handle_errors
def ledger_ls(
    ledger: LedgerPath = DEFAULT_LEDGER,
    as_json: AsJson = False,
    limit: Annotated[int | None, typer.Option(min=1, help="Show only the newest runs.")] = None,
) -> None:
    """List recorded runs, oldest first."""
    records: list[RunRecord] = []
    if ledger.is_file():
        with Ledger(ledger) as handle:
            records = handle.list_runs(limit=limit)
    if as_json:
        typer.echo(json.dumps([_record_dict(r) for r in records], indent=2))
        return
    if not records:
        typer.echo("No runs recorded.")
        return
    headers = ("run", "kind", "config", "data", "seed", "trials", "hypothesis", "status")
    rows = [
        (
            r.run_id,
            r.kind,
            short_hash(r.config_hash),
            short_hash(r.data_hash) if r.data_hash else "-",
            str(r.seed),
            str(r.trials),
            r.hypothesis or "-",
            r.status,
        )
        for r in records
    ]
    table = Table(box=box.SIMPLE_HEAD, pad_edge=False)
    needed = 0
    for index, header in enumerate(headers):
        # Identifiers must never be truncated, so every column keeps its full width.
        widest = max(len(header), *(len(row[index]) for row in rows))
        table.add_column(header, no_wrap=True, min_width=widest)
        needed += widest + 3
    for row in rows:
        table.add_row(*row)
    console = Console(highlight=False, width=max(_console().width, needed))
    console.print(table)


@ledger_app.command("show")
@handle_errors
def ledger_show(
    run_id: Annotated[str, typer.Argument(help="Run id, for example r-20261207-0001.")],
    ledger: LedgerPath = DEFAULT_LEDGER,
    as_json: AsJson = False,
) -> None:
    """Show every field of one run."""
    with _open_existing(ledger) as handle:
        record = handle.get(run_id)
    data = _record_dict(record)
    if as_json:
        typer.echo(json.dumps(data, indent=2))
        return
    width = max(len(key) for key in data)
    for key, value in data.items():
        typer.echo(f"{key.ljust(width)}  {value if value is not None else '-'}")


@ledger_app.command("check")
@handle_errors
def ledger_check(ledger: LedgerPath = DEFAULT_LEDGER) -> None:
    """Verify the hash chain of the whole ledger."""
    with _open_existing(ledger) as handle:
        problems = handle.verify_chain()
        count = len(handle)
    if problems:
        for problem in problems:
            typer.echo(problem, err=True)
        raise typer.Exit(code=1)
    typer.echo(f"Ledger intact: {count} runs, hash chain verified.")


@data_app.command("inspect")
@handle_errors
def data_inspect(
    file: Annotated[Path, typer.Argument(help="Binance aggTrades CSV file.")],
    as_json: AsJson = False,
) -> None:
    """Validate an aggTrades CSV file and summarize it."""
    report = inspect_aggtrades(file)
    if as_json:
        typer.echo(json.dumps(report.to_dict(), indent=2))
        return
    facts = {
        "file": file.name,
        "trades": f"{report.n_trades:,}",
        "time range (ms)": f"{report.time_min_ms} to {report.time_max_ms}",
        "price range": f"{report.price_min:,.2f} to {report.price_max:,.2f}",
        "notional (USD)": f"{report.notional_usd:,.0f}",
        "base volume": f"{report.base_volume:,.3f}",
        "data hash": short_hash(report.data_hash),
    }
    width = max(len(key) for key in facts)
    for key, value in facts.items():
        typer.echo(f"{key.ljust(width)}  {value}")
    typer.echo("columns:")
    for column in report.columns:
        note = "used" if column.used else "not used"
        if column.empty:
            note += ", empty"
        typer.echo(f"  {column.name}: {note}")
    for warning in report.warnings:
        typer.echo(f"warning: {warning}")


@app.command("selftest")
@handle_errors
def selftest(
    ledger: LedgerPath = DEFAULT_LEDGER,
    as_json: AsJson = False,
    record: Annotated[
        bool, typer.Option("--record/--no-record", help="Append the outcome to the ledger.")
    ] = True,
) -> None:
    """Check that hashing and seeded randomness still give the pinned answers."""
    results = run_selftest()
    report = report_dict(results)
    run_id: str | None = None
    if record:
        ledger.parent.mkdir(parents=True, exist_ok=True)
        with Ledger(ledger) as handle:
            run_id = handle.append(
                RunInput(
                    kind="selftest",
                    config={"checks": [r.name for r in results]},
                    seed=SELFTEST_SEED,
                    result=report,
                    metrics={"checks": len(results), "failed": sum(not r.passed for r in results)},
                )
            ).run_id
    if as_json:
        typer.echo(json.dumps({**report, "run_id": run_id}, indent=2))
    else:
        for r in results:
            typer.echo(f"{'ok  ' if r.passed else 'FAIL'} {r.name}: {r.detail}")
        if run_id:
            typer.echo(f"recorded as {run_id}")
    if not report["passed"]:
        raise typer.Exit(code=1)


def main() -> None:
    """Console entry point."""
    app()
