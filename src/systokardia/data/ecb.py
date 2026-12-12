"""ECB euro foreign exchange reference rates through the ECB Data Portal API (ADR 0009).

What was verified in the ECB's own API documentation (data.ecb.europa.eu/help/api, read on
2026-12-09): the entry point ``https://data-api.ecb.europa.eu/service/``, the query shape
``data/<flow>/<series key>?<parameters>``, the series key ``D.USD.EUR.SP00.A`` in flow ``EXR``
(dimensions joined by dots, in DSD order), ``startPeriod``/``endPeriod`` as ``YYYY-MM-DD`` for
daily data, ``detail=full`` for data plus attributes, and ``format=structurespecificdata`` for
SDMX-ML 2.1 structure specific data. A 404 means no results.

The message is parsed by the SDMX-ML 2.1 layout: one ``Series`` element whose XML attributes
are the dimensions and series attributes, with ``Obs`` children whose attributes include
``TIME_PERIOD`` and ``OBS_VALUE``. Element names are matched without their namespace.

Terms (ECB policy on the reuse of ESCB statistics): reuse is free if the source is quoted,
statistics and their metadata must not be modified, and third-party data is excluded. So values
are kept as delivered (the original text beside its float64 reading), series attributes are
kept verbatim in the dataset record, nothing computed goes into the table, and each series must
pass a reuse check before it is cached: its source agency must be the ECB (see
docs/DATA_SOURCES.md).

This module does no networking itself: requests go through the :class:`Fetcher` it is given.
"""

from __future__ import annotations

import calendar
import contextlib
import hashlib
import math
import os
import re
import stat
import tempfile
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import polars as pl

from systokardia.core.errors import DataError
from systokardia.core.files import place_new_file
from systokardia.core.hashing import canonical_json
from systokardia.core.names import check_period
from systokardia.data.home import DataHome
from systokardia.data.normalize import ColumnSpec, TableSchema
from systokardia.data.provider import DatasetMeta, Fetcher, ProviderTerms, SourceFile

PROVIDER_NAME = "ecb"
DATASET = "exr"
BASE_URL = "https://data-api.ecb.europa.eu/service/"
ATTRIBUTION = "Source: ECB statistics"
TERMS_URL = (
    "https://www.ecb.europa.eu/stats/ecb_statistics/governance_and_quality_framework/"
    "html/usage_policy.en.html"
)
#: The page has no version and no date; no copy of it was hashed (ADR 0009, DATA_SOURCES.md).
TERMS = ProviderTerms(
    title="ECB policy regarding the reuse of ESCB statistics",
    version="unversioned",
    date=None,
    document_sha256=None,
    date_read="2026-12-09",
    license="free reuse if the source is quoted; statistics and metadata unmodified",
    redistribution="unmodified series with the attribution; third-party data excluded",
    publishable="series_with_attribution",
)
FORMAT = "SDMX-ML 2.1 structure specific data"
MAX_MESSAGE_BYTES = 8 << 20

ECB_SCHEMA = TableSchema(
    name="ecb-series",
    columns=(
        ColumnSpec(name="time_period", kind="string"),
        ColumnSpec(name="obs_value", kind="string", nullable=True),
        ColumnSpec(name="value", kind="float64", nullable=True),
        ColumnSpec(name="obs_attributes", kind="string"),
    ),
    sort_key=("time_period",),
)

_PART = re.compile(r"^[A-Z0-9_]{1,16}$")
_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_NUMBER = re.compile(r"^[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?$")


@dataclass(frozen=True)
class SeriesKey:
    """One ECB series: dataflow and series key. Only single daily ``EXR`` series for now."""

    flow: str
    key: str

    @property
    def symbol(self) -> str:
        """The key as a path name: dots become hyphens."""
        return self.key.replace(".", "-")

    @property
    def text(self) -> str:
        """``<flow>.<key>``, as the ECB Data Portal writes it."""
        return f"{self.flow}.{self.key}"


def parse_series_key(text: str) -> SeriesKey:
    """Read ``EXR.D.USD.EUR.SP00.A`` (or the path form ``D-USD-EUR-SP00-A``).

    Raises:
        DataError: for wildcards, OR lists, another flow or frequency, or a malformed key.
    """
    value = text.strip().upper()
    parts = value.split(".") if "." in value else ["EXR", *value.split("-")]
    if len(parts) != 6 or not all(_PART.fullmatch(p) for p in parts):
        raise DataError(f"{text!r} is not one ECB series key such as EXR.D.USD.EUR.SP00.A")
    if parts[0] != "EXR" or parts[1] != "D":
        raise DataError(f"{text!r}: only daily EXR series (EXR.D.*) are supported so far")
    return SeriesKey("EXR", ".".join(parts[1:]))


def month_url(series: SeriesKey, period: str) -> str:
    """The data query for one month of one series, with attributes, as structure specific XML."""
    month = check_period(period)
    last = calendar.monthrange(int(month[:4]), int(month[5:]))[1]
    return (
        f"{BASE_URL}data/{series.flow}/{series.key}"
        f"?startPeriod={month}-01&endPeriod={month}-{last:02d}"
        "&format=structurespecificdata&detail=full"
    )


def raw_name(series: SeriesKey, period: str) -> str:
    """File name of one cached month."""
    return f"{series.flow}-{series.symbol}-{check_period(period)}.xml"


@dataclass(frozen=True)
class ParsedSeries:
    """One series as delivered: its attributes and observations, every value as text."""

    series_attributes: dict[str, str]
    observations: list[dict[str, str]]


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _plain(attributes: Mapping[str, str]) -> dict[str, str]:
    """XML attributes without a namespace, as delivered."""
    return {name: value for name, value in attributes.items() if not name.startswith("{")}


def parse_message(data: bytes, period: str) -> ParsedSeries:
    """Parse one month of one series from an SDMX-ML 2.1 structure specific data message.

    Raises:
        DataError: for a DTD or entity, XML that does not parse, a message that is not
            structure specific data, not exactly one series, no observations, or a
            ``TIME_PERIOD`` that is missing, malformed, repeated or outside ``period``.
    """
    if b"<!DOCTYPE" in data or b"<!ENTITY" in data:
        raise DataError("the ECB message has a DOCTYPE or ENTITY declaration; refused")
    try:
        # DTDs and entities were refused above, so no entity expansion can happen here.
        root = ET.fromstring(data)  # noqa: S314
    except ET.ParseError as exc:
        raise DataError(f"the ECB message is not valid XML: {exc}") from exc
    if _local(root.tag) != "StructureSpecificData":
        raise DataError(f"expected StructureSpecificData, got {_local(root.tag)}")
    series = [element for element in root.iter() if _local(element.tag) == "Series"]
    if len(series) != 1:
        raise DataError(f"expected exactly one series in the message, got {len(series)}")
    observations = [_plain(o.attrib) for o in series[0] if _local(o.tag) == "Obs"]
    if not observations:
        raise DataError(f"the ECB message has no observations for {period}")
    seen: set[str] = set()
    for obs in observations:
        day = obs.get("TIME_PERIOD")
        if day is None:
            raise DataError("an observation has no TIME_PERIOD")
        if not _DATE.fullmatch(day):
            raise DataError(f"TIME_PERIOD {day!r} is not yyyy-mm-dd")
        if day[:7] != period:
            raise DataError(f"TIME_PERIOD {day} is outside {period}")
        if day in seen:
            raise DataError(f"TIME_PERIOD {day} appears twice")
        seen.add(day)
    return ParsedSeries(_plain(series[0].attrib), observations)


def _number(text: str | None) -> float | None:
    if text is None or not _NUMBER.fullmatch(text.strip()):
        return None
    value = float(text)
    return value if math.isfinite(value) else None


def series_table(parsed: ParsedSeries) -> pl.DataFrame:
    """The observations in :data:`ECB_SCHEMA`, in delivered order.

    ``obs_value`` is the text as delivered; ``value`` is its float64 reading, or null when the
    text is missing or not a finite number (such as ``NaN``). Other observation attributes are
    kept verbatim as canonical JSON.
    """
    rows = [
        (
            obs["TIME_PERIOD"],
            obs.get("OBS_VALUE"),
            _number(obs.get("OBS_VALUE")),
            canonical_json({k: v for k, v in obs.items() if k not in ("TIME_PERIOD", "OBS_VALUE")}),
        )
        for obs in parsed.observations
    ]
    return pl.DataFrame(
        rows,
        schema={
            "time_period": pl.String,
            "obs_value": pl.String,
            "value": pl.Float64,
            "obs_attributes": pl.String,
        },
        orient="row",
    )


@dataclass(frozen=True)
class ReuseRule:
    """A series attribute that must be present with one of ``allowed`` for reuse."""

    attribute: str
    allowed: frozenset[str]
    reason: str


#: Rules a series must pass before it is cached (see docs/DATA_SOURCES.md, check of 2026-12-12).
#: The ECB response for EXR.D.USD.EUR.SP00.A carries SOURCE_AGENCY="4F0", and the ECB Data
#: Portal page of the same series shows its source as "ECB". A series from any other source
#: agency may be third-party data, which the reuse policy excludes, so it is refused.
REUSE_RULES: tuple[ReuseRule, ...] = (
    ReuseRule(
        attribute="SOURCE_AGENCY",
        allowed=frozenset({"4F0"}),
        reason="only the ECB's own statistics; other source agencies may be third-party data",
    ),
)


def check_reuse(
    series: str, attributes: Mapping[str, str], rules: Sequence[ReuseRule]
) -> dict[str, Any]:
    """Check a series' attributes against the reuse rules and return the outcome to record.

    Raises:
        DataError: if no rules are configured, or an attribute is missing or not allowed.
    """
    if not rules:
        raise DataError(
            f"{series}: the ECB reuse check is not configured yet, so no series is accepted; "
            "the attributes that mark third-party or restricted data have not been verified "
            "(see docs/DATA_SOURCES.md)"
        )
    for rule in rules:
        value = attributes.get(rule.attribute)
        if value not in rule.allowed:
            raise DataError(
                f"{series}: refused, {rule.attribute} is {value!r}, allowed "
                f"{', '.join(sorted(rule.allowed))} ({rule.reason})"
            )
    return {
        "outcome": "passed",
        "rules": [
            {"attribute": r.attribute, "allowed": sorted(r.allowed), "reason": r.reason}
            for r in rules
        ],
    }


def _write_new(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".part")
    os.close(handle)
    temp = Path(name)
    try:
        temp.write_bytes(data)
        try:
            place_new_file(temp, path)
        except FileExistsError as exc:
            raise DataError(f"{path} already exists; it is never replaced") from exc
    finally:
        with contextlib.suppress(FileNotFoundError):
            temp.unlink()
    path.chmod(stat.S_IREAD | stat.S_IRGRP | stat.S_IROTH)


def _fetched_at(path: Path) -> str:
    return datetime.fromtimestamp(path.stat().st_mtime, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


class EcbMonth:
    """One month of one series, cached and checked. Implements ``TableDataset``."""

    schema = ECB_SCHEMA

    def __init__(self, meta: DatasetMeta, parsed: ParsedSeries) -> None:
        self._meta = meta
        self._parsed = parsed

    @property
    def meta(self) -> DatasetMeta:
        """Metadata, with the series attributes verbatim and the reuse check outcome."""
        return self._meta

    def table(self) -> pl.DataFrame:
        """The observations in :data:`ECB_SCHEMA`."""
        return series_table(self._parsed)


class EcbProvider:
    """Daily euro reference rates from the ECB Data Portal, one month per request.

    A month is requested once and the response is kept read-only in the raw cache. Every open,
    cached or not, parses the message and runs the reuse check, and a refused series is never
    cached.
    """

    name = PROVIDER_NAME
    dataset = DATASET
    terms = TERMS

    def __init__(
        self,
        home: DataHome,
        fetcher: Fetcher,
        *,
        reuse_rules: Sequence[ReuseRule] | None = None,
    ) -> None:
        self._home = home
        self._fetcher = fetcher
        self._rules = reuse_rules

    def open(self, symbol: str, period: str) -> EcbMonth:
        """Fetch (once), parse and check one month of a series given by key or path name.

        Raises:
            DataError: for a bad key or month, a failed request, a message that does not
                parse, or a series that fails the reuse check.
        """
        series = parse_series_key(symbol)
        url = month_url(series, period)
        name = raw_name(series, period)
        target = self._home.raw_path(PROVIDER_NAME, series.symbol, DATASET, name)
        cached = target.exists()
        data = (
            target.read_bytes()
            if cached
            else self._fetcher.get_bytes(url, max_bytes=MAX_MESSAGE_BYTES)
        )
        parsed = parse_message(data, period)
        rules = REUSE_RULES if self._rules is None else self._rules
        outcome = check_reuse(series.text, parsed.series_attributes, rules)
        if not cached:
            _write_new(target, data)
        table = series_table(parsed)
        meta = DatasetMeta(
            provider=PROVIDER_NAME,
            dataset=DATASET,
            symbol=series.symbol,
            period=period,
            terms=TERMS,
            accessed_at=_fetched_at(target),
            sources=(SourceFile(name=name, url=url, sha256=hashlib.sha256(data).hexdigest()),),
            details={
                "series_key": series.text,
                "format": FORMAT,
                "series_attributes": parsed.series_attributes,
                "reuse_check": outcome,
                "attribution": ATTRIBUTION,
                "terms_url": TERMS_URL,
                "observations": table.height,
                "values_not_numbers": table["value"].null_count(),
                "checksum_method": "none published; SHA-256 computed on receipt",
            },
        )
        return EcbMonth(meta, parsed)


def write_fixture(home: DataHome, series_text: str, period: str, out_dir: Path) -> list[Path]:
    """Copy one fetched month verbatim into ``out_dir`` with a checksum and an attribution notice.

    Only for ECB series, whose terms allow unmodified series with attribution. Binance data is
    never written as a fixture (ADR 0004).

    Raises:
        DataError: if the month was not fetched, or a target file already exists.
    """
    series = parse_series_key(series_text)
    name = raw_name(series, period)
    source = home.raw_path(PROVIDER_NAME, series.symbol, DATASET, name)
    if not source.is_file():
        raise DataError(f"{series.text} {period} is not in the raw cache; fetch it first")
    data = source.read_bytes()
    targets = [out_dir / name, out_dir / f"{name}.sha256", out_dir / f"{name}.NOTICE.txt"]
    existing = [str(t) for t in targets if t.exists()]
    if existing:
        raise DataError(f"{', '.join(existing)} already exists; fixtures are never replaced")
    notice = (
        f"{ATTRIBUTION}\n\n"
        f"{name} is the unmodified response of the ECB Data Portal to\n"
        f"{month_url(series, period)}\n"
        f"fetched at {_fetched_at(source)} ({FORMAT}).\n"
        f"Reuse under the ECB statistics reuse policy: {TERMS_URL}\n"
        "Do not edit this file; the checksum beside it covers its exact bytes.\n"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_new(targets[0], data)
    _write_new(targets[1], f"{hashlib.sha256(data).hexdigest()}  {name}\n".encode())
    _write_new(targets[2], notice.encode())
    return targets
