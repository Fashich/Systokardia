"""Known-answer runs built on the synthetic generators (ADR 0006 ``ka-*`` families).

A known-answer run has a truth fixed by construction. It is recorded with run kind
``known_answer`` in a ``ka-*`` family, never counts as a trial, and has a registered runner, so
``ledger verify`` can re-execute it.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

import numpy as np
from pydantic import Field

from systokardia.core.config import Config
from systokardia.core.hashing import sha256_hex
from systokardia.core.rng import RunRng
from systokardia.data.synthetic import GENERATOR_VERSION, zero_edge_returns
from systokardia.ledger import Ledger, RunInput, RunRecord
from systokardia.runs.registry import RunContext, RunOutput

ZERO_EDGE_KIND = "synthetic-zero-edge"
ZERO_EDGE_FAMILY = "ka-zero-edge"
#: Two-sided 5% critical value of the standard normal, used to count significant strategies.
CRITICAL_T = 1.96


class ZeroEdgeConfig(Config):
    """Sizes of a zero-edge run: ``n_strategies`` columns of ``n_obs`` returns with sd ``sigma``."""

    version: Literal[1] = GENERATOR_VERSION
    n_obs: int = Field(ge=2)
    n_strategies: int = Field(ge=1)
    sigma: float = Field(gt=0.0)


def zero_edge_runner(context: RunContext) -> RunOutput:
    """Generate the zero-edge returns and report the share of strategies with ``|t| > 1.96``.

    The result holds the SHA-256 of the returns (little-endian float64, row-major), so the run
    is identified by its exact values.
    """
    config = ZeroEdgeConfig.model_validate(context.config)
    returns = zero_edge_returns(
        config.n_obs, config.n_strategies, config.sigma, RunRng(context.seed).generator("returns")
    )
    t = returns.mean(axis=0) / (returns.std(axis=0, ddof=1) / np.sqrt(config.n_obs))
    share = float(np.mean(np.abs(t) > CRITICAL_T))
    digest = sha256_hex(np.ascontiguousarray(returns, dtype="<f8").tobytes())
    return RunOutput(
        result={"returns_sha256": digest, "true_mean": 0.0, "significant_share": share},
        metrics={"strategies": config.n_strategies, "significant_share": share},
    )


def record_zero_edge(
    ledger: Ledger,
    config: ZeroEdgeConfig,
    *,
    seed: int,
    family: str = ZERO_EDGE_FAMILY,
    now: datetime | None = None,
) -> RunRecord:
    """Run the zero-edge known-answer check and record it as a ``known_answer`` run."""
    output = zero_edge_runner(
        RunContext(config=config.model_dump(mode="json"), seed=seed, datasets=())
    )
    return ledger.append(
        RunInput(
            kind=ZERO_EDGE_KIND,
            run_kind="known_answer",
            config=config,
            seed=seed,
            family=family,
            result=output.result,
            metrics=output.metrics,
        ),
        now=now,
    )
