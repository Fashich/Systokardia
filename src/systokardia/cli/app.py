"""Command-line front end. A thin layer over the core: no business logic lives here."""

from __future__ import annotations

import functools
import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Annotated, Any

import typer
from pydantic import ValidationError
from rich import box
from rich.console import Console
from rich.table import Table

from systokardia import __version__
from systokardia.core import (
    ConfigError,
    DataError,
    LedgerError,
    SystokardiaError,
    file_hash,
    run_selftest,
    short_hash,
)
from systokardia.core.selftest import SELFTEST_SEED, report_dict
from systokardia.data import (
    HOME_ENV,
    DataHome,
    NormalizationReport,
    inspect_aggtrades,
    query_parquet,
)
from systokardia.data.bar_datasets import DEFAULT_BATCH_ROWS, build_bar_dataset
from systokardia.data.bars import (
    BarConfig,
    DollarBarConfig,
    TimeBarConfig,
    VolumeBarConfig,
    parse_bar_config,
)
from systokardia.data.binance_vision import BinanceVisionProvider
from systokardia.data.ecb import PROVIDER_NAME as ECB_PROVIDER
from systokardia.data.ecb import EcbProvider, parse_series_key, write_fixture
from systokardia.data.fetch import PoliteFetcher
from systokardia.data.manifest import (
    load_manifest,
    manifest_from_records,
    verify_manifest,
    write_manifest,
)
from systokardia.data.provider import (
    Fetcher,
    MarketDataProvider,
    TableDataset,
    store_provider_dataset,
    store_table_dataset,
)
from systokardia.data.synthetic import PROVIDER, SyntheticConfig, build_synthetic_dataset
from systokardia.ledger import (
    DatasetRecord,
    Ledger,
    Registration,
    RunInput,
    RunRecord,
    copy_ledger,
    load_registration,
)
from systokardia.publish import LocalIdentity, export_static, verify_bundle
from systokardia.runs import verify_run
from systokardia.validation import load_report, render_report

#: Where the CLI kept the ledger before it moved into the data home (ADR 0007).
LEGACY_LEDGER = Path(".systokardia") / "ledger.sqlite3"

app = typer.Typer(
    name="systokardia",
    help="Auditable risk research lab: market ECG analysis, validation, and a run ledger.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
)
ledger_app = typer.Typer(help="Inspect the run ledger.", no_args_is_help=True)
data_app = typer.Typer(help="Inspect datasets and query the Parquet cache.", no_args_is_help=True)
hypothesis_app = typer.Typer(
    help="Pre-register hypotheses and inspect registrations.", no_args_is_help=True
)
app.add_typer(ledger_app, name="ledger")
app.add_typer(data_app, name="data")
app.add_typer(hypothesis_app, name="hypothesis")
report_app = typer.Typer(help="Read recorded validation reports.", no_args_is_help=True)
app.add_typer(report_app, name="report")

LedgerPath = Annotated[
    Path | None,
    typer.Option(
        "--ledger",
        envvar="SYSTOKARDIA_LEDGER",
        dir_okay=False,
        help="Ledger file. Defaults to ledger.sqlite in the data home.",
    ),
]
AsJson = Annotated[bool, typer.Option("--json", help="Print machine-readable JSON.")]
HomePath = Annotated[
    Path | None,
    typer.Option(
        "--home",
        envvar=HOME_ENV,
        file_okay=False,
        help="Data home. Defaults to the per-user data directory.",
    ),
]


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


def _ledger_path(ledger: Path | None, home: Path | None) -> Path:
    """The ledger to use: ``--ledger``, else ``<home>/ledger.sqlite``.

    While the data home has no ledger yet but the old ``.systokardia/ledger.sqlite3`` exists,
    the old file is used and a warning names the command that copies it.
    """
    if ledger is not None:
        return ledger
    target = DataHome.resolve(home).ledger_path
    if not target.exists() and LEGACY_LEDGER.is_file():
        typer.echo(
            f"warning: using the old ledger at {LEGACY_LEDGER}; run 'systokardia ledger copy' "
            f"to copy it to {target}",
            err=True,
        )
        return LEGACY_LEDGER
    return target


def _open_existing(path: Path) -> Ledger:
    if not path.is_file():
        raise LedgerError(f"no ledger at {path}")
    return Ledger(path)


def _record_dict(record: RunRecord) -> dict[str, Any]:
    return record.model_dump()


def _trial_label(record: RunRecord) -> str:
    """Trial index of a run; a repeat of an earlier trial is marked with ``=``."""
    if record.trial_index is None:
        return "-"
    return str(record.trial_index) if record.counted else f"={record.trial_index}"


def _print_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> None:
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


def _print_fields(data: dict[str, Any]) -> None:
    width = max(len(key) for key in data)
    for key, value in data.items():
        typer.echo(f"{key.ljust(width)}  {value if value is not None else '-'}")


def _ledger_ls_families(ledger: Path, as_json: bool) -> None:
    summaries = []
    if ledger.is_file():
        with Ledger(ledger) as handle:
            summaries = handle.family_summaries()
    if as_json:
        typer.echo(json.dumps([s.model_dump() for s in summaries], indent=2))
        return
    if not summaries:
        typer.echo("No families registered.")
        return
    headers = (
        "family",
        "created",
        "registrations",
        "latest",
        "trials",
        "confirmatory",
        "eval passes",
        "status",
    )
    rows = [
        (
            s.family_id,
            s.created_at,
            str(s.registrations),
            s.latest_registration,
            str(s.trials),
            str(s.confirmatory_trials),
            str(s.evaluation_passes),
            s.status,
        )
        for s in summaries
    ]
    _print_table(headers, rows)


@ledger_app.command("ls")
@ledger_app.command("list", hidden=True)
@handle_errors
def ledger_ls(
    ledger: LedgerPath = None,
    home: HomePath = None,
    as_json: AsJson = False,
    limit: Annotated[int | None, typer.Option(min=1, help="Show only the newest runs.")] = None,
    families: Annotated[
        bool, typer.Option("--families", help="List hypothesis families instead of runs.")
    ] = False,
) -> None:
    """List recorded runs, oldest first, or the hypothesis families with --families."""
    ledger = _ledger_path(ledger, home)
    if families:
        _ledger_ls_families(ledger, as_json)
        return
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
    headers = (
        "run",
        "kind",
        "run kind",
        "family",
        "config",
        "data",
        "seed",
        "trial",
        "trials",
        "status",
    )
    rows = [
        (
            r.run_id,
            r.kind,
            r.run_kind,
            r.family or "-",
            short_hash(r.config_hash),
            short_hash(r.data_hash) if r.data_hash else "-",
            str(r.seed),
            _trial_label(r),
            str(r.trials),
            r.status,
        )
        for r in records
    ]
    _print_table(headers, rows)


@ledger_app.command("show")
@handle_errors
def ledger_show(
    run_id: Annotated[str, typer.Argument(help="Run id, for example r-20261207-0001.")],
    ledger: LedgerPath = None,
    home: HomePath = None,
    as_json: AsJson = False,
) -> None:
    """Show every field of one run."""
    ledger = _ledger_path(ledger, home)
    with _open_existing(ledger) as handle:
        record = handle.get(run_id)
    data = _record_dict(record)
    if as_json:
        typer.echo(json.dumps(data, indent=2))
        return
    _print_fields(data)


@ledger_app.command("check")
@handle_errors
def ledger_check(ledger: LedgerPath = None, home: HomePath = None) -> None:
    """Verify the hash chain of the whole ledger."""
    ledger = _ledger_path(ledger, home)
    with _open_existing(ledger) as handle:
        problems = handle.verify_chain()
        runs = len(handle)
        families = len(handle.list_families())
        registrations = len(handle.list_registrations())
    if problems:
        for problem in problems:
            typer.echo(problem, err=True)
        raise typer.Exit(code=1)
    typer.echo(
        f"Ledger intact: {runs} runs, {families} families, {registrations} registrations, "
        "hash chain verified."
    )


@ledger_app.command("verify")
@handle_errors
def ledger_verify(
    run_id: Annotated[str, typer.Argument(help="Run id, for example r-20261207-0001.")],
    ledger: LedgerPath = None,
    home: HomePath = None,
    as_json: AsJson = False,
) -> None:
    """Verify the hash chain, then re-execute one run and compare it with its record.

    Exit code 0 when the run reproduces, 1 when it does not or the chain is broken, and 2 when
    its kind cannot be re-executed yet. A completed re-execution is recorded as a verify run.
    """
    ledger = _ledger_path(ledger, home)
    with _open_existing(ledger) as handle:
        report = verify_run(handle, run_id, home=DataHome.resolve(home))
        records = handle.record_count()
    code = {"pass": 0, "fail": 1, "chain_broken": 1, "not_re_executable": 2}[report.outcome]
    if as_json:
        typer.echo(json.dumps(report.to_dict(), indent=2))
        raise typer.Exit(code=code)
    if report.outcome == "chain_broken":
        for problem in report.chain_problems:
            typer.echo(problem)
        typer.echo(f"hash chain broken; run {run_id} was not re-executed.")
        raise typer.Exit(code=code)
    typer.echo(f"hash chain verified ({records} records).")
    if report.outcome == "not_re_executable":
        typer.echo(
            f"run {run_id} (kind {report.kind}): not re-executable yet; no runner is "
            "registered for this kind."
        )
        raise typer.Exit(code=code)
    for warning in report.warnings:
        typer.echo(f"warning: {warning}")
    recomputed = short_hash(report.recomputed_result_hash or "")
    if report.outcome == "pass":
        typer.echo(f"run {run_id} (kind {report.kind}): pass, result hash {recomputed} matches.")
    else:
        typer.echo(f"run {run_id} (kind {report.kind}): FAIL, {len(report.differences)} differ:")
        for diff in report.differences:
            typer.echo(
                f"  {diff.field}: recorded {diff.recorded!r}, recomputed {diff.recomputed!r}"
            )
    if report.verify_run_id:
        typer.echo(f"recorded as {report.verify_run_id}")
    raise typer.Exit(code=code)


@ledger_app.command("copy")
@handle_errors
def ledger_copy(
    source: Annotated[
        Path,
        typer.Option("--from", dir_okay=False, help="Ledger to copy."),
    ] = LEGACY_LEDGER,
    home: HomePath = None,
) -> None:
    """Copy a ledger to ledger.sqlite in the data home. The original is never changed."""
    target = DataHome.resolve(home).ledger_path
    count = copy_ledger(source, target)
    typer.echo(f"copied {count} records from {source.resolve()} to {target}")
    typer.echo(f"the hash chain of the copy verifies; {source} is left in place")


def _registration_json(registration: Registration) -> str:
    return json.dumps(registration.model_dump(mode="json"), indent=2)


@report_app.command("show")
@handle_errors
def report_show(
    run_id: Annotated[str, typer.Argument(help="Run id of the report, e.g. r-20261207-0001.")],
    ledger: LedgerPath = None,
    home: HomePath = None,
    as_json: AsJson = False,
) -> None:
    """Show a validation report after checking its file against the ledger."""
    ledger = _ledger_path(ledger, home)
    with _open_existing(ledger) as handle:
        report = load_report(handle, DataHome.resolve(home), run_id)
    if as_json:
        typer.echo(json.dumps(report.model_dump(mode="json"), indent=2))
        return
    typer.echo(render_report(report), nl=False)


@hypothesis_app.command("register")
@handle_errors
def hypothesis_register(
    file: Annotated[Path, typer.Argument(help="Registration file (JSON, see ADR 0006).")],
    ledger: LedgerPath = None,
    home: HomePath = None,
    as_json: AsJson = False,
) -> None:
    """Record a pre-registration in the ledger before any confirmatory run."""
    ledger = _ledger_path(ledger, home)
    source = load_registration(file)
    with Ledger(ledger) as handle:
        registration = handle.register(source)
    if as_json:
        typer.echo(_registration_json(registration))
        return
    typer.echo(f"registered {registration.registration_id}")
    _print_fields(
        {
            "family": registration.family,
            "supersedes": registration.supersedes,
            "hypotheses": len(registration.hypotheses),
            "max_trials": registration.max_trials,
            "post_hoc": registration.post_hoc,
            "content_hash": registration.content_hash,
            "record_hash": short_hash(registration.record_hash),
        }
    )


@hypothesis_app.command("ls")
@handle_errors
def hypothesis_ls(
    ledger: LedgerPath = None,
    home: HomePath = None,
    as_json: AsJson = False,
    family: Annotated[str | None, typer.Option(help="Show only this family.")] = None,
) -> None:
    """List registrations, oldest first."""
    ledger = _ledger_path(ledger, home)
    registrations: list[Registration] = []
    if ledger.is_file():
        with Ledger(ledger) as handle:
            registrations = handle.list_registrations(family=family)
    if as_json:
        typer.echo(json.dumps([r.model_dump(mode="json") for r in registrations], indent=2))
        return
    if not registrations:
        typer.echo("No registrations recorded.")
        return
    headers = ("registration", "family", "created", "max_trials", "supersedes", "title")
    rows = [
        (
            r.registration_id,
            r.family,
            r.created_at,
            str(r.max_trials),
            r.supersedes or "-",
            r.title,
        )
        for r in registrations
    ]
    _print_table(headers, rows)


@hypothesis_app.command("show")
@handle_errors
def hypothesis_show(
    registration_id: Annotated[str, typer.Argument(help="Registration id, e.g. reg-20261207-01.")],
    ledger: LedgerPath = None,
    home: HomePath = None,
    as_json: AsJson = False,
) -> None:
    """Show one registration in full."""
    ledger = _ledger_path(ledger, home)
    with _open_existing(ledger) as handle:
        r = handle.get_registration(registration_id)
    if as_json:
        typer.echo(_registration_json(r))
        return
    _print_fields(
        {
            "registration_id": r.registration_id,
            "family": r.family,
            "title": r.title,
            "created_at": r.created_at,
            "supersedes": r.supersedes,
            "max_trials": r.max_trials,
            "post_hoc": r.post_hoc,
            "content_hash": r.content_hash,
            "record_hash": r.record_hash,
        }
    )
    typer.echo("hypotheses:")
    for h in r.hypotheses:
        typer.echo(f"  {h.id} ({h.direction}, {h.primary_metric}): {h.statement}")
        typer.echo(f"    baselines: {', '.join(h.baselines)}")
    typer.echo("grid:")
    for name in sorted(r.grid.parameters):
        values = ", ".join(
            json.dumps(v) if isinstance(v, str) else str(v) for v in r.grid.parameters[name]
        )
        typer.echo(f"  {name}: {values}")
    scope = r.data_scope
    typer.echo("data_scope:")
    typer.echo(f"  provider: {scope.provider}")
    typer.echo(f"  symbol: {scope.symbol}")
    for label, period in (("calibration", scope.calibration), ("evaluation", scope.evaluation)):
        typer.echo(f"  {label}: {period.start.isoformat()} to {period.end.isoformat()}")
    typer.echo(f"  manifest_hash: {scope.manifest_hash}")
    typer.echo("analysis:")
    for key, value in r.analysis.model_dump().items():
        typer.echo(f"  {key}: {value}")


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


def _dataset_rows(home: DataHome, ledger: Path) -> list[dict[str, Any]]:
    """One row per cached file or recorded dataset, compared with the latest record.

    ``earlier_records`` counts the records before the latest one for the same file, and
    ``content_changed`` is true when any of them has another content hash.
    """
    history: dict[tuple[str, str, str, str], list[DatasetRecord]] = {}
    if ledger.is_file():
        with Ledger(ledger) as handle:
            for stored in handle.list_datasets():
                key = (stored.provider, stored.symbol, stored.dataset, stored.period)
                history.setdefault(key, []).append(stored)
    records = {key: stored[-1] for key, stored in history.items()}
    files = {(f.provider, f.symbol, f.dataset, f.period): f.path for f in home.list_parquet()}
    rows: list[dict[str, Any]] = []
    for key in sorted(records.keys() | files.keys()):
        record, path = records.get(key), files.get(key)
        if record is None:
            status = "no record"
        elif path is None:
            status = "file missing"
        else:
            status = "ok" if file_hash(path) == record.file_hash else "file changed"
        rows.append(
            {
                "provider": key[0],
                "symbol": key[1],
                "dataset": key[2],
                "period": key[3],
                "status": status,
                "dataset_id": record.dataset_id if record else None,
                "rows": record.row_count if record else None,
                "content_hash": record.content_hash if record else None,
                "earlier_records": len(history.get(key, [])[:-1]),
                "content_changed": any(
                    earlier.content_hash != record.content_hash
                    for earlier in history.get(key, [])[:-1]
                )
                if record
                else False,
                "path": str(path) if path else None,
            }
        )
    return rows


@data_app.command("ls")
@handle_errors
def data_ls(
    home: HomePath = None,
    ledger: LedgerPath = None,
    as_json: AsJson = False,
) -> None:
    """List cached Parquet files and their dataset records, checking each file hash."""
    ledger = _ledger_path(ledger, home)
    rows = _dataset_rows(DataHome.resolve(home), ledger)
    if as_json:
        typer.echo(json.dumps(rows, indent=2))
        return
    if not rows:
        typer.echo("No datasets.")
        return
    _print_table(
        ["dataset", "period", "rows", "record", "content", "status", "history"],
        [
            [
                f"{r['provider']}/{r['symbol']}/{r['dataset']}",
                r["period"],
                "-" if r["rows"] is None else f"{r['rows']:,}",
                r["dataset_id"] or "-",
                short_hash(r["content_hash"]) if r["content_hash"] else "-",
                r["status"],
                f"changed ({r['earlier_records']} earlier)" if r["content_changed"] else "-",
            ]
            for r in rows
        ],
    )


def _dataset_parts(dataset: str) -> tuple[str, str, str]:
    parts = dataset.split("/")
    if len(parts) != 3:
        raise DataError(f"--dataset must be PROVIDER/SYMBOL/DATASET, got {dataset!r}")
    return parts[0], parts[1], parts[2]


#: Providers the CLI can fetch from. Each builds its provider from a data home and a fetcher.
PROVIDERS: dict[str, Callable[[DataHome, Fetcher], MarketDataProvider]] = {
    "binance-vision": BinanceVisionProvider,
    ECB_PROVIDER: EcbProvider,
}


def _fetcher() -> Fetcher:
    """The network layer for ``data fetch``: sequential, rate-limited, retrying."""
    return PoliteFetcher()


def _latest_record(ledger: Path, key: tuple[str, str, str, str]) -> DatasetRecord | None:
    if not ledger.is_file():
        return None
    with Ledger(ledger) as handle:
        found = [
            r for r in handle.list_datasets() if (r.provider, r.symbol, r.dataset, r.period) == key
        ]
    return found[-1] if found else None


@data_app.command("fetch")
@handle_errors
def data_fetch(
    provider: Annotated[str, typer.Option("--provider", help="Provider: binance-vision or ecb.")],
    month: Annotated[str, typer.Option("--month", help="Month to fetch, yyyy-mm.")],
    symbol: Annotated[
        str | None, typer.Option("--symbol", help="Symbol, e.g. BTCUSDT (binance-vision).")
    ] = None,
    series: Annotated[
        str | None, typer.Option("--series", help="Series key, e.g. EXR.D.USD.EUR.SP00.A (ecb).")
    ] = None,
    home: HomePath = None,
    ledger: LedgerPath = None,
    as_json: AsJson = False,
) -> None:
    """Download one month, verify it, normalize it, cache it and record it.

    Files are fetched once: a month already in the Parquet cache is not fetched again, and a
    verified download in the raw cache is reused.
    """
    if provider not in PROVIDERS:
        raise DataError(f"unknown provider {provider!r}; use one of {', '.join(PROVIDERS)}")
    if provider == ECB_PROVIDER:
        if series is None or symbol is not None:
            raise DataError("ecb takes --series (e.g. EXR.D.USD.EUR.SP00.A) and no --symbol")
        symbol = parse_series_key(series).symbol
    else:
        if symbol is None or series is not None:
            raise DataError(f"{provider} takes --symbol (e.g. BTCUSDT) and no --series")
        symbol = symbol.upper()
    ledger = _ledger_path(ledger, home)
    data_home = DataHome.resolve(home)
    source = PROVIDERS[provider](data_home, _fetcher())
    key = (provider, symbol, source.dataset, month)
    if data_home.parquet_path(*key).exists():
        record = _latest_record(ledger, key)
        if as_json:
            payload = {
                "status": "cached",
                "record": record.model_dump(mode="json") if record else None,
            }
            typer.echo(json.dumps(payload, indent=2))
        else:
            typer.echo(
                f"{provider}/{symbol}/{source.dataset} {month} is already cached; nothing fetched "
                f"(record {record.dataset_id if record else 'none'})."
            )
        return
    dataset = source.open(symbol, month)
    data_home.ensure()
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with Ledger(ledger) as handle:
        if isinstance(dataset, TableDataset):
            record = store_table_dataset(data_home, handle, dataset)
        else:
            record = store_provider_dataset(data_home, handle, dataset)
    if as_json:
        typer.echo(
            json.dumps({"status": "fetched", "record": record.model_dump(mode="json")}, indent=2)
        )
        return
    meta = dataset.meta
    terms = meta.terms
    facts = {
        "dataset": f"{record.provider}/{record.symbol}/{record.dataset} {record.period}",
        "record": record.dataset_id,
        "rows": f"{record.row_count:,}",
        "content": short_hash(record.content_hash),
    }
    details = meta.details
    if "series_key" in details:
        facts["series"] = details["series_key"]
        facts["not numbers"] = f"{details['values_not_numbers']} (kept as delivered)"
        facts["reuse check"] = details["reuse_check"]["outcome"]
        facts["attribution"] = details["attribution"]
    else:
        facts["time unit"] = f"{details['time_unit']} (detected from the file)"
        facts["header row"] = "yes" if details["header"] else "no"
    dated = f" ({terms.date})" if terms.date else ""
    facts["terms"] = f"{terms.title} {terms.version}{dated}, {terms.license}"
    for source_file in meta.sources:
        facts["source"] = f"{source_file.name} {short_hash(source_file.sha256)}"
    width = max(len(name) for name in facts)
    for name, value in facts.items():
        typer.echo(f"{name.ljust(width)}  {value}")
    for warning in NormalizationReport.model_validate(record.report).warnings():
        typer.echo(f"warning: {warning}")


@data_app.command("fixture")
@handle_errors
def data_fixture(
    series: Annotated[str, typer.Option("--series", help="ECB series, e.g. EXR.D.USD.EUR.SP00.A.")],
    month: Annotated[str, typer.Option("--month", help="Fetched month, yyyy-mm.")],
    out: Annotated[
        Path, typer.Option("--out", file_okay=False, help="Folder, e.g. tests/fixtures/ecb.")
    ],
    home: HomePath = None,
) -> None:
    """Copy one fetched ECB month verbatim as a test fixture, with checksum and attribution.

    Only ECB series can be written as fixtures; Binance data is never committed.
    """
    written = write_fixture(DataHome.resolve(home), series, month, out)
    typer.echo(f"Wrote a verbatim slice with its checksum and notice to {out}:")
    for path in written:
        typer.echo(f"  {path.name}")


@data_app.command("synthetic")
@handle_errors
def data_synthetic(
    config: Annotated[
        Path, typer.Option("--config", dir_okay=False, help="Synthetic dataset config (JSON).")
    ],
    home: HomePath = None,
    ledger: LedgerPath = None,
    as_json: AsJson = False,
) -> None:
    """Generate a synthetic trade dataset with known truth and store it, marked synthetic.

    For tests and known-answer checks only: synthetic data is never exported or shown as market
    data (ADR 0009 decision 6).
    """
    try:
        parsed = SyntheticConfig.model_validate_json(config.read_text(encoding="utf-8"))
    except OSError as exc:
        raise DataError(f"cannot read {config}: {exc.strerror or exc}") from exc
    except ValidationError as exc:
        raise ConfigError(f"invalid synthetic config {config}: {exc}") from exc
    ledger = _ledger_path(ledger, home)
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with Ledger(ledger) as handle:
        built = build_synthetic_dataset(DataHome.resolve(home), handle, parsed)
    if as_json:
        payload = {
            "synthetic": True,
            "created": built.created,
            "name": built.name,
            "config_hash": parsed.digest(),
            "truth": built.truth,
            "records": [r.model_dump(mode="json") for r in built.records],
        }
        typer.echo(json.dumps(payload, indent=2))
        return
    typer.echo(
        "warning: synthetic data, for tests and known-answer checks only; it is never exported "
        "or shown as market data."
    )
    state = "stored" if built.created else "already stored; nothing written"
    typer.echo(f"{PROVIDER}/{parsed.symbol}/{built.name}: {state}")
    typer.echo(f"config  {short_hash(parsed.digest())}")
    for record in built.records:
        typer.echo(f"{record.period}  {record.row_count:,} rows  record {record.dataset_id}")


BAR_KINDS = ("time", "volume", "dollar", "tick-imbalance")


def _bar_config(
    kind: str | None, threshold: float | None, seconds: int | None, config: Path | None
) -> BarConfig:
    if config is not None:
        if kind is not None or threshold is not None or seconds is not None:
            raise DataError("give either --config or --kind with its settings, not both")
        try:
            data = json.loads(config.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise DataError(f"cannot read bar config {config}: {exc}") from exc
        if not isinstance(data, dict):
            raise DataError(f"bar config {config} must be a JSON object")
        try:
            return parse_bar_config(data)
        except ValidationError as exc:
            raise DataError(f"bar config {config} is not valid: {exc}") from exc
    if kind is None:
        raise DataError(f"give --kind ({', '.join(BAR_KINDS)}) or --config")
    try:
        if kind == "time":
            if seconds is None or threshold is not None:
                raise DataError("time bars take --seconds and no --threshold")
            return TimeBarConfig(seconds=seconds)
        if kind in ("volume", "dollar"):
            if threshold is None or seconds is not None:
                raise DataError(f"{kind} bars take --threshold and no --seconds")
            if kind == "volume":
                return VolumeBarConfig(threshold=threshold)
            return DollarBarConfig(threshold=threshold)
    except ValidationError as exc:
        raise DataError(f"bar settings are not valid: {exc}") from exc
    if kind == "tick-imbalance":
        raise DataError("tick imbalance bars have several settings; give them with --config")
    raise DataError(f"unknown bar kind {kind!r}; use one of {', '.join(BAR_KINDS)}")


@data_app.command("bars")
@handle_errors
def data_bars(
    dataset: Annotated[str, typer.Option("--dataset", help="Trades, PROVIDER/SYMBOL/DATASET.")],
    start: Annotated[str, typer.Option("--from", help="First month, yyyy-mm.")],
    end: Annotated[str, typer.Option("--to", help="Last month, yyyy-mm.")],
    kind: Annotated[
        str | None, typer.Option("--kind", help=f"Bar kind: {', '.join(BAR_KINDS)}.")
    ] = None,
    threshold: Annotated[
        float | None, typer.Option("--threshold", help="Volume or dollar threshold.")
    ] = None,
    seconds: Annotated[
        int | None, typer.Option("--seconds", help="Time bar length; must divide a day.")
    ] = None,
    config: Annotated[
        Path | None,
        typer.Option("--config", dir_okay=False, help="Bar config as a JSON file (any kind)."),
    ] = None,
    batch_rows: Annotated[
        int, typer.Option("--batch-rows", min=1, help="Trades read per chunk.")
    ] = DEFAULT_BATCH_ROWS,
    home: HomePath = None,
    ledger: LedgerPath = None,
    as_json: AsJson = False,
) -> None:
    """Build bars over a range of cached trade months and store them, one file per month.

    Thresholds are given, never fitted on these trades. The months are read as one stream, so
    bars that span a month boundary stay whole. The partial bar at the end is reported only.
    """
    bar_config = _bar_config(kind, threshold, seconds, config)
    provider, symbol, source = _dataset_parts(dataset)
    ledger = _ledger_path(ledger, home)
    data_home = DataHome.resolve(home)
    with _open_existing(ledger) as handle:
        build = build_bar_dataset(
            data_home,
            handle,
            provider=provider,
            symbol=symbol,
            dataset=source,
            start=start,
            end=end,
            config=bar_config,
            batch_rows=batch_rows,
        )
    report = build.report
    if as_json:
        payload = {
            "status": "built" if build.created else "exists",
            "dataset": f"{provider}/{symbol}/{build.name}",
            "identity": build.identity,
            "config": build.config.model_dump(mode="json"),
            "report": report.model_dump(mode="json"),
            "records": [r.model_dump(mode="json") for r in build.records],
        }
        typer.echo(json.dumps(payload, indent=2))
        return
    if not build.created:
        typer.echo(f"{provider}/{symbol}/{build.name} is already built; nothing written.")
    facts = {
        "dataset": f"{provider}/{symbol}/{build.name}",
        "identity": short_hash(build.identity),
        "range": f"{start} to {end}",
        "trades": f"{report.trades:,}",
        "bars": f"{report.bars:,}",
    }
    if report.sign_rule:
        facts["sign rule"] = report.sign_rule
    if report.partial:
        facts["partial bar"] = f"{report.partial.trade_count:,} trades, not counted as a bar"
    if report.kind == "time":
        facts["gaps"] = f"{report.gap_count:,} ({report.empty_buckets:,} empty buckets)"
    width = max(len(name) for name in facts)
    for name, value in facts.items():
        typer.echo(f"{name.ljust(width)}  {value}")
    for record in build.records:
        typer.echo(f"{record.period}  {record.row_count:>8,} bars  {record.dataset_id}")


@data_app.command("manifest")
@handle_errors
def data_manifest(
    dataset: Annotated[str, typer.Option("--dataset", help="PROVIDER/SYMBOL/DATASET.")],
    months: Annotated[
        list[str], typer.Option("--month", help="Month to include, yyyy-mm. Repeat for more.")
    ],
    title: Annotated[str, typer.Option("--title", help="Name of the case-study dataset.")],
    out: Annotated[Path, typer.Option("--out", dir_okay=False, help="Manifest file to write.")],
    home: HomePath = None,
    ledger: LedgerPath = None,
) -> None:
    """Write a manifest (source file names and SHA-256) from recorded months."""
    provider, symbol, name = _dataset_parts(dataset)
    ledger = _ledger_path(ledger, home)
    records = []
    for month in months:
        record = _latest_record(ledger, (provider, symbol, name, month))
        if record is None:
            raise DataError(f"no dataset record for {dataset} {month}; fetch it first")
        records.append(record)
    path = write_manifest(manifest_from_records(title, records), out)
    typer.echo(f"wrote {path} with {len(records)} month{'' if len(records) == 1 else 's'}")


@data_app.command("verify-manifest")
@handle_errors
def data_verify_manifest(
    manifest: Annotated[Path, typer.Argument(help="Manifest file (JSON).")],
    directory: Annotated[
        Path | None,
        typer.Option("--dir", file_okay=False, help="Folder of downloaded files, by name."),
    ] = None,
    home: HomePath = None,
    as_json: AsJson = False,
) -> None:
    """Check downloaded source files against a manifest. Exit code 1 if any file differs."""
    loaded = load_manifest(manifest)
    if directory is not None:
        checks = verify_manifest(loaded, directory=directory)
    else:
        checks = verify_manifest(loaded, home=DataHome.resolve(home))
    if as_json:
        typer.echo(
            json.dumps(
                [
                    {
                        "name": c.name,
                        "path": str(c.path),
                        "status": c.status,
                        "expected": c.expected,
                        "actual": c.actual,
                    }
                    for c in checks
                ],
                indent=2,
            )
        )
    else:
        _print_table(
            ["file", "status", "expected", "actual"],
            [
                [
                    c.name,
                    c.status,
                    short_hash(c.expected),
                    short_hash(c.actual) if c.actual else "-",
                ]
                for c in checks
            ],
        )
        good = sum(c.status == "ok" for c in checks)
        typer.echo(f"{good} of {len(checks)} files match the manifest")
    if any(c.status != "ok" for c in checks):
        raise typer.Exit(code=1)


@data_app.command("query")
@handle_errors
def data_query(
    sql: Annotated[str, typer.Argument(help="One SELECT statement. The dataset is table 'data'.")],
    dataset: Annotated[
        str, typer.Option("--dataset", help="PROVIDER/SYMBOL/DATASET, read as table 'data'.")
    ],
    home: HomePath = None,
    max_rows: Annotated[int, typer.Option("--max-rows", min=1, help="Rows to print.")] = 50,
    as_json: AsJson = False,
) -> None:
    """Run a read-only SQL query over one cached dataset (every period)."""
    files = DataHome.resolve(home).dataset_files(*_dataset_parts(dataset))
    if not files:
        raise DataError(f"no files for {dataset} in the cache")
    result = query_parquet(sql, {"data": files})
    if as_json:
        typer.echo(json.dumps(result.to_dicts(), indent=2, default=str))
        return
    shown = result.head(max_rows)
    _print_table(
        shown.columns,
        [["-" if v is None else str(v) for v in row] for row in shown.iter_rows()],
    )
    if result.height > shown.height:
        typer.echo(f"showing {shown.height} of {result.height} rows")


@app.command("export-static")
@handle_errors
def export_static_command(
    out: Annotated[
        Path, typer.Option("--out", file_okay=False, help="Empty or new directory for the bundle.")
    ],
    home: HomePath = None,
    ledger: LedgerPath = None,
    as_json: AsJson = False,
) -> None:
    """Write the deterministic public bundle: ledger records, dataset provenance, manifest.

    Only provenance and aggregates leave the machine; never raw files, Parquet or series. The
    export refuses synthetic datasets, known-answer runs and records holding local paths or
    names, because the hash chain cannot be published with records left out.
    """
    path = _ledger_path(ledger, home)
    identity = LocalIdentity.current(DataHome.resolve(home).root, path)
    with _open_existing(path) as handle:
        result = export_static(handle, out, identity)
    if as_json:
        payload = {
            "out": str(result.out),
            "bundle_hash": result.bundle_hash,
            "ledger_tip": result.ledger_tip,
            "records": result.records,
            "datasets": result.datasets,
            "files": [{"path": f.path, "sha256": f.sha256, "bytes": f.size} for f in result.files],
        }
        typer.echo(json.dumps(payload, indent=2))
        return
    typer.echo(f"wrote {len(result.files)} files to {result.out}")
    typer.echo(f"records {result.records}  datasets {result.datasets}")
    typer.echo(f"ledger tip  {short_hash(result.ledger_tip)}")
    typer.echo(f"bundle      {short_hash(result.bundle_hash)}")


@app.command("verify-static")
@handle_errors
def verify_static_command(
    bundle: Annotated[Path, typer.Argument(file_okay=False, help="Bundle directory to check.")],
) -> None:
    """Check a public bundle: allowed files only, manifest hashes and the ledger hash chain."""
    check = verify_bundle(bundle)
    typer.echo(f"bundle ok: {check.files} files, {check.records} records")
    typer.echo(f"ledger tip  {short_hash(check.ledger_tip)}")
    typer.echo(f"bundle      {short_hash(check.bundle_hash)}")


@app.command("selftest")
@handle_errors
def selftest(
    ledger: LedgerPath = None,
    home: HomePath = None,
    as_json: AsJson = False,
    record: Annotated[
        bool, typer.Option("--record/--no-record", help="Append the outcome to the ledger.")
    ] = True,
) -> None:
    """Check that hashing and seeded randomness still give the pinned answers."""
    ledger = _ledger_path(ledger, home)
    results = run_selftest()
    report = report_dict(results)
    run_id: str | None = None
    if record:
        ledger.parent.mkdir(parents=True, exist_ok=True)
        with Ledger(ledger) as handle:
            run_id = handle.append(
                RunInput(
                    kind="selftest",
                    run_kind="selftest",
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
