"""Synthetic generators with known truth, for tests and known-answer checks only (FR-D4).

ADR 0009 decision 6: synthetic output is never shown as market data. Every synthetic dataset is
stored under provider ``synthetic`` with a name starting ``synthetic-`` and a ledger record
marked ``synthetic = true``; :mod:`systokardia.data.publication` refuses to export it.

Generators draw only from named streams of :class:`systokardia.core.rng.RunRng`:

- :func:`fgn`: fractional Gaussian noise with Hurst exponent ``H``, exact by circulant
  embedding (Davies and Harte, 1987).
- :func:`acd_durations`: ACD(1,1) durations (Engle and Russell, 1998) with exponential errors:
  ``x_t = psi_t * e_t``, ``psi_t = omega + alpha * x_{t-1} + beta * psi_{t-1}``, started at the
  unconditional mean ``omega / (1 - alpha - beta)``.
- :func:`piecewise_normal`: independent normal values with mean and sd changing at planted
  indices.
- :func:`zero_edge_returns`: strategy returns with zero true mean.

:func:`synthetic_trades` turns trade times and log price increments into the trade table of
:data:`systokardia.data.provider.TRADE_SCHEMA`, so the bar builders accept it.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Annotated, Any, Literal, Self

import numpy as np
import numpy.typing as npt
import polars as pl
from pydantic import Field, model_validator

from systokardia.core.config import Config
from systokardia.core.errors import ConfigError, DataError
from systokardia.core.names import NAME_PATTERN
from systokardia.core.rng import RunRng
from systokardia.data.home import DataHome
from systokardia.data.provider import TRADE_SCHEMA
from systokardia.data.store import store_dataset
from systokardia.ledger import DatasetRecord, Ledger
from systokardia.ledger.datasets import SYNTHETIC_PREFIX, SYNTHETIC_PROVIDER

PROVIDER = SYNTHETIC_PROVIDER
GENERATOR_VERSION: Literal[1] = 1
MAX_ROWS = 10_000_000
#: How generated values become trades, recorded with every synthetic dataset.
TRADE_MAPPING = (
    "trade i at start + sum of the first i durations (fixed spacing or ACD), rounded to whole "
    "microseconds; price_i = p0 * exp(sum of increments 0..i); qty 1; agg_id, first_id and "
    "last_id = i + 1; is_buyer_maker false when the price rose, true when it fell, the previous "
    "value when unchanged (false for a first unchanged trade); is_best_match empty"
)

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]


def fgn(n: int, hurst: float, sigma: float, rng: np.random.Generator) -> FloatArray:
    """``n`` values of fractional Gaussian noise with Hurst exponent ``hurst`` and sd ``sigma``.

    Raises:
        ConfigError: if ``n < 2``, ``hurst`` is not in (0, 1) or ``sigma <= 0``.
    """
    if n < 2:
        raise ConfigError(f"fgn needs n >= 2, got {n}")
    if not 0.0 < hurst < 1.0:
        raise ConfigError(f"the Hurst exponent must be in (0, 1), got {hurst}")
    if not sigma > 0.0:
        raise ConfigError(f"sigma must be positive, got {sigma}")
    k = np.arange(n + 1, dtype=np.float64)
    two_h = 2.0 * hurst
    gamma = 0.5 * sigma**2 * ((k + 1.0) ** two_h - 2.0 * k**two_h + np.abs(k - 1.0) ** two_h)
    row = np.concatenate([gamma, gamma[-2:0:-1]])
    eigen = np.fft.fft(row).real
    if eigen.min() < -1e-9 * eigen.max():
        raise ConfigError(f"circulant embedding failed for H = {hurst} and n = {n}")
    eigen = np.clip(eigen, 0.0, None)
    size = row.size
    normals = rng.standard_normal(size) + 1j * rng.standard_normal(size)
    values: FloatArray = np.fft.fft(np.sqrt(eigen / size) * normals).real[:n]
    return values


def acd_durations(
    n: int, omega: float, alpha: float, beta: float, rng: np.random.Generator
) -> FloatArray:
    """``n`` ACD(1,1) durations with unit-mean exponential errors.

    Raises:
        ConfigError: if ``n < 1``, ``omega <= 0``, ``alpha`` or ``beta`` is negative, or
            ``alpha + beta >= 1`` (no finite mean).
    """
    if n < 1:
        raise ConfigError(f"acd needs n >= 1, got {n}")
    if not omega > 0.0 or alpha < 0.0 or beta < 0.0 or alpha + beta >= 1.0:
        raise ConfigError(
            f"ACD(1,1) needs omega > 0, alpha, beta >= 0 and alpha + beta < 1; "
            f"got {omega}, {alpha}, {beta}"
        )
    errors = rng.exponential(1.0, n)
    out = np.empty(n, dtype=np.float64)
    psi = omega / (1.0 - alpha - beta)
    previous = psi
    for t in range(n):
        if t:
            psi = omega + alpha * previous + beta * psi
        previous = psi * float(errors[t])
        out[t] = previous
    return out


def piecewise_normal(
    n: int, segments: Sequence[tuple[int, float, float]], rng: np.random.Generator
) -> FloatArray:
    """``n`` independent normal values; ``segments`` lists ``(start index, mean, sd)``.

    Raises:
        ConfigError: if the first segment does not start at 0, starts are not strictly
            increasing and below ``n``, or an sd is not positive.
    """
    if not segments or segments[0][0] != 0:
        raise ConfigError("the first segment must start at index 0")
    starts = [s[0] for s in segments]
    if any(b <= a for a, b in itertools.pairwise(starts)) or starts[-1] >= n:
        raise ConfigError(f"segment starts must increase and stay below n = {n}: {starts}")
    if any(not sd > 0.0 for _, _, sd in segments):
        raise ConfigError("every segment sd must be positive")
    values = rng.standard_normal(n)
    ends = [*starts[1:], n]
    for (start, mean, sd), end in zip(segments, ends, strict=True):
        values[start:end] = mean + sd * values[start:end]
    out: FloatArray = values
    return out


def zero_edge_returns(
    n_obs: int, n_strategies: int, sigma: float, rng: np.random.Generator
) -> FloatArray:
    """Returns of ``n_strategies`` strategies with zero true mean, one column each.

    Raises:
        ConfigError: if a size is below 2 or ``sigma <= 0``.
    """
    if n_obs < 2 or n_strategies < 1 or not sigma > 0.0:
        raise ConfigError("zero-edge returns need n_obs >= 2, n_strategies >= 1, sigma > 0")
    out: FloatArray = sigma * rng.standard_normal((n_obs, n_strategies))
    return out


def synthetic_trades(times_us: IntArray, increments: FloatArray, p0: float) -> pl.DataFrame:
    """Trades in :data:`TRADE_SCHEMA` from trade times and log price increments.

    See :data:`TRADE_MAPPING` for the rules.

    Raises:
        DataError: if the inputs differ in length, times decrease, or ``p0 <= 0``.
    """
    times = np.asarray(times_us, dtype=np.int64)
    steps = np.asarray(increments, dtype=np.float64)
    if times.shape != steps.shape:
        raise DataError("times and increments must have the same length")
    if not p0 > 0.0:
        raise DataError(f"p0 must be positive, got {p0}")
    if times.size > 1 and bool(np.any(np.diff(times) < 0)):
        raise DataError("trade times must be non-decreasing")
    sides: list[bool] = []
    side = False
    for step in steps.tolist():
        if step > 0.0:
            side = False
        elif step < 0.0:
            side = True
        sides.append(side)
    ids = np.arange(1, times.size + 1, dtype=np.int64)
    return pl.DataFrame(
        {
            "agg_id": ids,
            "price": p0 * np.exp(np.cumsum(steps)),
            "qty": np.ones(times.size, dtype=np.float64),
            "first_id": ids,
            "last_id": ids,
            "time_us": times,
            "is_buyer_maker": sides,
            "is_best_match": pl.Series([None] * times.size, dtype=pl.Boolean),
        },
        schema={
            "agg_id": pl.Int64,
            "price": pl.Float64,
            "qty": pl.Float64,
            "first_id": pl.Int64,
            "last_id": pl.Int64,
            "time_us": pl.Int64,
            "is_buyer_maker": pl.Boolean,
            "is_best_match": pl.Boolean,
        },
    )


# ---------------------------------------------------------------- configs


class FixedTimes(Config):
    """Trades ``seconds`` apart."""

    kind: Literal["fixed"] = "fixed"
    seconds: float = Field(gt=0.0)


class AcdTimes(Config):
    """Trade durations from ACD(1,1), in seconds."""

    kind: Literal["acd"] = "acd"
    omega: float = Field(gt=0.0)
    alpha: float = Field(ge=0.0)
    beta: float = Field(ge=0.0)

    @model_validator(mode="after")
    def _finite_mean(self) -> Self:
        if self.alpha + self.beta >= 1.0:
            raise ValueError("ACD(1,1) needs alpha + beta < 1")
        return self


class FgnPrices(Config):
    """Log price increments from fractional Gaussian noise."""

    kind: Literal["fgn"] = "fgn"
    hurst: float = Field(gt=0.0, lt=1.0)
    sigma: float = Field(gt=0.0)


class Segment(Config):
    """One segment of a break series: from index ``start``, normal with ``mean`` and ``sd``."""

    start: int = Field(ge=0)
    mean: float
    sd: float = Field(gt=0.0)


class BreakPrices(Config):
    """Log price increments with mean and sd breaks at planted indices."""

    kind: Literal["breaks"] = "breaks"
    segments: tuple[Segment, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        starts = [s.start for s in self.segments]
        if starts[0] != 0 or any(b <= a for a, b in itertools.pairwise(starts)):
            raise ValueError("segments start at 0 and their starts strictly increase")
        return self


class SyntheticConfig(Config):
    """Everything that defines one synthetic trade dataset. Its digest is its identity."""

    version: Literal[1] = GENERATOR_VERSION
    symbol: Annotated[str, Field(pattern=NAME_PATTERN)] = "SYNTH"
    seed: int = Field(ge=0)
    start: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")
    n: int = Field(ge=2, le=MAX_ROWS)
    p0: float = Field(default=100.0, gt=0.0)
    times: Annotated[FixedTimes | AcdTimes, Field(discriminator="kind")]
    prices: Annotated[FgnPrices | BreakPrices, Field(discriminator="kind")]

    @model_validator(mode="after")
    def _fits(self) -> Self:
        datetime.strptime(self.start, "%Y-%m-%dT%H:%M:%SZ")
        if isinstance(self.prices, BreakPrices) and self.prices.segments[-1].start >= self.n:
            raise ValueError(f"segment starts must stay below n = {self.n}")
        return self

    def start_us(self) -> int:
        """The start as microseconds since the epoch, UTC."""
        moment = datetime.strptime(self.start, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC)
        return int(moment.timestamp()) * 1_000_000

    def dataset_name(self) -> str:
        """``synthetic-<price kind>-<first 8 hex of the digest>``."""
        return f"{SYNTHETIC_PREFIX}{self.prices.kind}-{self.digest()[:8]}"


@dataclass(frozen=True)
class SyntheticBuild:
    """The result of :func:`build_synthetic_dataset`."""

    name: str
    config: SyntheticConfig
    truth: dict[str, Any]
    records: tuple[DatasetRecord, ...]
    created: bool


def generate(config: SyntheticConfig) -> tuple[pl.DataFrame, dict[str, Any]]:
    """The trade table of ``config`` and its ground truth. Same config, same table."""
    rng = RunRng(config.seed)
    times_cfg, prices_cfg = config.times, config.prices
    truth: dict[str, Any] = {}
    if isinstance(times_cfg, FixedTimes):
        durations = np.full(config.n, times_cfg.seconds)
        truth["times"] = times_cfg.model_dump(mode="json")
    else:
        durations = acd_durations(
            config.n, times_cfg.omega, times_cfg.alpha, times_cfg.beta, rng.generator("times")
        )
        mean = times_cfg.omega / (1.0 - times_cfg.alpha - times_cfg.beta)
        truth["times"] = {**times_cfg.model_dump(mode="json"), "mean_duration_s": mean}
    offsets = np.concatenate([[0.0], np.cumsum(durations[:-1])])
    times = config.start_us() + np.rint(offsets * 1_000_000).astype(np.int64)
    if isinstance(prices_cfg, FgnPrices):
        steps = fgn(config.n, prices_cfg.hurst, prices_cfg.sigma, rng.generator("prices"))
        truth["prices"] = prices_cfg.model_dump(mode="json")
    else:
        segments = [(s.start, s.mean, s.sd) for s in prices_cfg.segments]
        steps = piecewise_normal(config.n, segments, rng.generator("prices"))
        truth["prices"] = {
            **prices_cfg.model_dump(mode="json"),
            "breaks": [
                {"index": s.start, "time_us": int(times[s.start])} for s in prices_cfg.segments[1:]
            ],
        }
    return synthetic_trades(times, steps, config.p0), truth


def _months(frame: pl.DataFrame) -> pl.Series:
    return pl.from_epoch(frame["time_us"], time_unit="us").dt.strftime("%Y-%m")


def build_synthetic_dataset(
    home: DataHome,
    ledger: Ledger,
    config: SyntheticConfig,
    *,
    compression: str = "zstd",
    now: datetime | None = None,
) -> SyntheticBuild:
    """Generate ``config`` and store it per UTC month of trade time, marked synthetic.

    When every month is already stored, nothing is written and the stored records are
    returned.

    Raises:
        DataError: if the dataset is partly stored (cached files are never replaced).
    """
    frame, truth = generate(config)
    name = config.dataset_name()
    months = _months(frame)
    periods = sorted(set(months.to_list()))
    paths = [home.parquet_path(PROVIDER, config.symbol, name, p) for p in periods]
    if all(path.exists() for path in paths):
        records = ledger.list_datasets()
        stored = tuple(
            next(
                r
                for r in reversed(records)
                if (r.provider, r.symbol, r.dataset, r.period) == (PROVIDER, config.symbol, name, p)
            )
            for p in periods
        )
        return SyntheticBuild(name, config, truth, stored, created=False)
    if any(path.exists() for path in paths):
        raise DataError(
            f"{PROVIDER}/{config.symbol}/{name} is partly stored; files are never replaced"
        )
    provenance = {
        "synthetic": {
            "generator_version": GENERATOR_VERSION,
            "config": config.model_dump(mode="json"),
            "config_hash": config.digest(),
            "seed": config.seed,
            "truth": truth,
            "trade_mapping": TRADE_MAPPING,
            "split": "utc month of time_us",
        }
    }
    home.ensure()
    records_out = tuple(
        store_dataset(
            home,
            ledger,
            frame.filter(months == period),
            schema=TRADE_SCHEMA,
            provider=PROVIDER,
            symbol=config.symbol,
            dataset=name,
            period=period,
            provenance=provenance,
            compression=compression,
            now=now,
            synthetic=True,
        )
        for period in periods
    )
    return SyntheticBuild(name, config, truth, records_out, created=True)
