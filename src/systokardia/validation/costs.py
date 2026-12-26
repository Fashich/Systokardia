"""Transaction costs: every return-based number in a validation report is net of these.

The net return of observation ``t`` is ``gross[t] - turnover[t] * (fee_bps + slippage_bps) / 1e4``.
``turnover[t]`` is the notional traded for that observation as a fraction of capital, counting
buys and sells: entering a full position is 1, reversing it is 2. Costs are linear in the traded
notional; market impact, funding and borrowing costs are not modelled.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated, Literal

import numpy as np
import numpy.typing as npt
from pydantic import Field

from systokardia.core.config import Config
from systokardia.core.errors import DataError
from systokardia.core.hashing import sha256_hex

FloatArray = npt.NDArray[np.float64]
_Bps = Annotated[float, Field(ge=0.0, allow_inf_nan=False)]


class CostModel(Config):
    """Cost assumptions per unit of traded notional, in basis points. Nothing has a default.

    ``source`` says where the numbers come from; it is printed in the report.
    """

    version: Literal[1] = 1
    fee_bps: _Bps
    slippage_bps: _Bps
    source: Annotated[str, Field(min_length=1, pattern=r"\S")]

    @property
    def rate(self) -> float:
        """Total cost as a fraction of the traded notional."""
        return (self.fee_bps + self.slippage_bps) / 1e4


@dataclass(frozen=True, eq=False)
class TradedReturns:
    """Gross returns with the turnover that produced them, so that costs can be charged.

    Raises:
        DataError: if the two are not finite series of equal length, turnover is negative, or
            returns are not all zero while nothing was ever traded.
    """

    gross: npt.ArrayLike
    turnover: npt.ArrayLike

    def __post_init__(self) -> None:
        gross = np.array(self.gross, dtype=np.float64)
        turnover = np.array(self.turnover, dtype=np.float64)
        if gross.ndim != 1 or gross.shape != turnover.shape or gross.size == 0:
            raise DataError(
                "gross returns and turnover must be non-empty series of equal length, got shapes "
                f"{gross.shape} and {turnover.shape}"
            )
        if not (np.all(np.isfinite(gross)) and np.all(np.isfinite(turnover))):
            raise DataError("gross returns and turnover must be finite numbers")
        if np.any(turnover < 0.0):
            raise DataError("turnover must not be negative")
        if np.any(gross != 0.0) and not np.any(turnover > 0.0):
            raise DataError(
                "returns are not zero but turnover is zero everywhere; include the trades that "
                "opened the position, or costs would be left out"
            )
        gross.setflags(write=False)
        turnover.setflags(write=False)
        object.__setattr__(self, "gross", gross)
        object.__setattr__(self, "turnover", turnover)

    def __len__(self) -> int:
        return int(np.size(self.gross))

    def net(self, costs: CostModel) -> FloatArray:
        """Returns after costs."""
        gross = np.asarray(self.gross, dtype=np.float64)
        net: FloatArray = gross - np.asarray(self.turnover, dtype=np.float64) * costs.rate
        return net


def returns_sha256(returns: npt.ArrayLike) -> str:
    """SHA-256 of a return series as little-endian float64, for the ledger's ``returns_hash``."""
    return sha256_hex(np.ascontiguousarray(returns, dtype="<f8").tobytes())
