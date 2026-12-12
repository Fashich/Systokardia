"""Hand-built test inputs for the ECB provider tests.

Every SDMX message built here is written by hand in the SDMX-ML 2.1 structure specific layout.
None of it comes from the ECB: the rates are invented test values, and the series attribute
names and values only exercise the parser. They are not a record of what the ECB publishes.
They are to be replaced by verbatim slices cut with ``systokardia data fixture``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

MESSAGE_NS = "http://www.sdmx.org/resources/sdmxml/schemas/v2_1/message"
#: Test series attributes. Invented names and values, test input only.
TEST_SERIES: dict[str, str] = {
    "FREQ": "D",
    "CURRENCY": "USD",
    "CURRENCY_DENOM": "EUR",
    "EXR_TYPE": "SP00",
    "EXR_SUFFIX": "A",
    "TITLE": "Test series title (test input)",
    "TEST_REUSE": "open",
}
#: Test observations: date, value as text, extra attributes. Invented values.
TEST_OBS: tuple[tuple[str, str | None, dict[str, str]], ...] = (
    ("2024-01-02", "1.2345", {"OBS_STATUS": "A"}),
    ("2024-01-03", "1.2350", {"OBS_STATUS": "A"}),
    ("2024-01-04", "NaN", {"OBS_STATUS": "M"}),
    ("2024-01-05", None, {"OBS_STATUS": "L"}),
)


def _attrs(values: Mapping[str, str]) -> str:
    return "".join(f' {name}="{value}"' for name, value in values.items())


def make_sdmx(
    *,
    series: Mapping[str, str] | None = None,
    obs: Sequence[tuple[str, str | None, Mapping[str, str]]] = TEST_OBS,
    series_count: int = 1,
    series_ns: str | None = None,
    prolog: str = '<?xml version="1.0" encoding="UTF-8"?>',
) -> bytes:
    """An SDMX-ML 2.1 structure specific data message. Test input only."""
    series_values = dict(TEST_SERIES if series is None else series)
    xmlns = f' xmlns="{series_ns}"' if series_ns else ""
    observations = ""
    for day, value, extra in obs:
        values = {"TIME_PERIOD": day}
        if value is not None:
            values["OBS_VALUE"] = value
        observations += f"<Obs{_attrs({**values, **extra})}/>"
    one = f"<Series{xmlns}{_attrs(series_values)}>{observations}</Series>"
    body = one * series_count
    return (
        f"{prolog}"
        f'<message:StructureSpecificData xmlns:message="{MESSAGE_NS}">'
        "<message:Header><message:ID>TEST</message:ID></message:Header>"
        f'<message:DataSet action="Replace">{body}</message:DataSet>'
        "</message:StructureSpecificData>"
    ).encode()
