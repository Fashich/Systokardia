"""Plain-text rendering of a validation report. Every flag is followed by its raw numbers."""

from __future__ import annotations

from collections.abc import Mapping

from systokardia.validation.report import Section, ValidationReport, Value

#: Names shown first; the rest follow by name. Stored JSON has sorted keys, so the order cannot
#: come from the report itself.
_FIRST = (
    *("fold", "path", "confidence", "test", "baseline", "regression", "run_id"),
    *("pooled_mean_return", "quantile_sharpe", "median_sharpe", "dsr", "pbo", "evaluated_test"),
    *("adjusted_p_value", "p_value", "sharpe", "n_checks"),
)


def _ordered(values: Mapping[str, Value]) -> list[tuple[str, Value]]:
    rank = {name: i for i, name in enumerate(_FIRST)}
    return sorted(values.items(), key=lambda item: (rank.get(item[0], len(rank)), item[0]))


def _text(value: Value) -> str:
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "yes" if value else "no"
    return f"{value:.6g}" if isinstance(value, float) else str(value)


def _section(number: int, section: Section, invalid: bool) -> list[str]:
    flag = section.status.replace("_", " ").upper()
    if (
        invalid
        and section.status not in ("not_run", "not_applicable")
        and section.key != "known_answers"
    ):
        flag += " (not valid)"
    lines = ["", f"{number}. {section.title}: {flag}"]
    if section.reason is not None:
        lines.append(f"   reason: {section.reason}")
    lines += [f"   {name}: {_text(value)}" for name, value in _ordered(section.numbers)]
    lines += [
        "   - " + ", ".join(f"{name} {_text(value)}" for name, value in _ordered(row))
        for row in section.table
    ]
    limits = ", ".join(f"{name} {value:g}" for name, value in sorted(section.thresholds.items()))
    if limits:
        lines.append(f"   thresholds: {limits}")
    lines.append(f"   rule: {section.rule}")
    return lines


def render_report(report: ValidationReport) -> str:
    """Return the report as plain text, ending with a newline."""
    run, trials, costs = report.run, report.trials, report.config.costs
    lines = [f"Validation report v{report.version} for run {run.run_id}"]
    invalid = report.validity == "invalid"
    if invalid:
        lines.append("REPORT NOT VALID: a known-answer test failed. Do not use any result below.")
    elif report.validity == "not_established":
        lines.append("Validity not established: no known-answer tests were given.")
    lines += [
        f"overall: {report.overall.upper()} (worst flag of the assessed sections; read the "
        "numbers below)",
        *([] if report.scope_note is None else [f"scope: {report.scope_note}"]),
        f"run: kind {run.kind}, {run.run_kind}, family {run.family or '-'}, code "
        f"{run.code_version}",
        f"trials read from ledger: {trials.total} ({trials.exploration} exploration, "
        f"{trials.confirmatory} confirmatory, {trials.abandoned} abandoned)",
    ]
    if costs is None:
        lines.append("costs: none charged; the report has no traded returns")
    else:
        lines.append(
            f"costs: fee {costs.fee_bps:g} bps plus slippage {costs.slippage_bps:g} bps of traded "
            f"notional; source: {costs.source}"
        )
        lines.append("  every return-based number below is net of these costs")
    lines += [
        f"thresholds: v{report.thresholds_version}, sha256 {report.thresholds_hash} "
        "(project conventions)",
        f"config: sha256 {report.config_hash}",
    ]
    registration = report.registration
    if registration is None:
        lines.append("registration: none, the run is exploratory")
    else:
        lines.append(
            f"registration: {registration.registration_id} of {registration.created_at}, grid "
            f"{registration.max_trials}, evaluation passes {registration.evaluation_passes}"
            + (", post hoc" if registration.post_hoc else "")
        )
        lines += [f"  hypothesis {h.id}: {h.statement}" for h in registration.hypotheses]
        lines += [f"  deviation: {text}" for text in registration.deviations]
    for number, section in enumerate(report.sections, start=1):
        lines += _section(number, section, invalid)
    return "\n".join(lines) + "\n"
