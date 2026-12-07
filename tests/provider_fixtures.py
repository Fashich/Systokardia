"""Hand-built test inputs for the market data provider tests.

Every zip file, CSV row and checksum built here is a test input written by hand for these tests.
None of it is market data, and the prices, quantities and ids are not taken from any exchange.
The timestamps only sit in the ranges a real file would use, so unit detection can be tested.
"""

from __future__ import annotations

import hashlib
import io
import zipfile
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from systokardia.data.fetch import Response

#: Test rows: agg id, price, qty, first id, last id, time in milliseconds, buyer maker, best match.
TEST_ROWS_MS: tuple[tuple[int, str, str, int, int, int, str, str], ...] = (
    (101, "10.50000000", "0.25000000", 1001, 1002, 1_700_000_000_000, "True", "True"),
    (102, "10.75000000", "1.00000000", 1003, 1003, 1_700_000_000_250, "False", "True"),
    (103, "10.25000000", "2.50000000", 1004, 1006, 1_700_000_001_000, "True", "False"),
    (104, "10.50000000", "0.50000000", 1007, 1007, 1_700_000_001_000, "false", "true"),
)
#: A header row in the style of the documented column names. Test input only.
TEST_HEADER = (
    "agg_trade_id,price,quantity,first_trade_id,last_trade_id,transact_time,"
    "is_buyer_maker,is_best_match"
)


def make_csv(
    *, unit: str = "ms", header: bool = False, rows: Sequence[Sequence[object]] = ()
) -> str:
    """Return CSV text for the test rows, with times in ``unit`` ("ms" or "us")."""
    lines = [TEST_HEADER] if header else []
    for row in rows or TEST_ROWS_MS:
        values = list(row)
        if unit == "us":
            values[5] = int(str(values[5])) * 1000
        lines.append(",".join(str(value) for value in values))
    return "\n".join(lines) + "\n"


def make_zip(csv_text: str, member: str = "TESTUSDT-aggTrades-2024-01.csv") -> bytes:
    """Return a zip archive holding ``csv_text`` as one member. Test input only."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(member, csv_text)
    return buffer.getvalue()


def checksum_text(data: bytes, name: str) -> str:
    """Return a ``sha256sum`` style line for ``data`` under ``name``."""
    return f"{hashlib.sha256(data).hexdigest()}  {name}\n"


@dataclass
class FakeTransport:
    """An offline stand-in for the HTTP layer. It records every request it is given.

    ``routes`` maps a URL to the responses to give, in order; the last one repeats.
    """

    routes: dict[str, list[Response]] = field(default_factory=dict)
    calls: list[tuple[str, dict[str, str], float]] = field(default_factory=list)

    def add(self, url: str, *responses: Response) -> None:
        self.routes[url] = list(responses)

    def __call__(self, url: str, headers: Mapping[str, str], timeout: float) -> Response:
        self.calls.append((url, dict(headers), timeout))
        queue = self.routes.get(url)
        if not queue:
            return Response(404, {}, ())
        return queue.pop(0) if len(queue) > 1 else queue[0]

    @property
    def urls(self) -> list[str]:
        return [call[0] for call in self.calls]


def ok(data: bytes, chunk: int = 7) -> Response:
    """A 200 response that delivers ``data`` in small chunks."""
    return Response(200, {}, chunks(data, chunk))


def chunks(data: bytes, size: int) -> Iterable[bytes]:
    return tuple(data[i : i + size] for i in range(0, len(data), size))


@dataclass
class FakeClock:
    """A monotonic clock that only moves when the fetcher sleeps."""

    now: float = 1000.0
    sleeps: list[float] = field(default_factory=list)

    def time(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def write_file(path: Path, data: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path
