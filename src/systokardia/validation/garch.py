"""GARCH(1,1) and GJR-GARCH(1,1) variance forecasts by Gaussian quasi-maximum likelihood (FR-V8).

After Bollerslev (1986) and Glosten, Jagannathan and Runkle (1993). With ``e[t]`` the return
minus the mean of the training returns::

    s2[t] = omega + (alpha + gamma * (e[t-1] < 0)) * e[t-1] ** 2 + beta * s2[t-1]

and ``gamma = 0`` for GARCH(1,1). The recursion starts at the training variance. ``s2[t]`` uses
returns before ``t`` only.

Estimation maximizes the Gaussian likelihood with SciPy's SLSQP and analytic gradients, on
returns scaled to unit variance, from the fixed starting points :data:`STARTS`. The constraints
are ``omega > 0``, ``alpha >= 0``, ``alpha + gamma >= 0``, ``beta >= 0`` and a persistence
``alpha + gamma / 2 + beta`` of at most :data:`MAX_PERSISTENCE`. The best of the starts is used.
If the optimizer did not report success there, the fit is "not computable" with the optimizer's
message; no parameters are returned. A fit that ends on a constraint is reported in
``at_bound``: such parameters are valid for forecasting but are not a regular optimum (with
``alpha`` and ``alpha + gamma`` at zero, ``beta`` is not identified).

EGARCH is not implemented.
"""

from __future__ import annotations

import math
from typing import Annotated, Literal

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, Field
from scipy.optimize import minimize  # type: ignore[import-untyped]
from scipy.signal import lfilter  # type: ignore[import-untyped]

from systokardia.core.config import Config
from systokardia.validation.results import NotComputable

FloatArray = npt.NDArray[np.float64]
#: Largest persistence the optimizer may reach.
MAX_PERSISTENCE = 0.9999
#: Smallest ``omega`` in units of the training variance.
MIN_OMEGA = 1e-8
#: Starting values of (reaction to a squared return, ``beta``).
STARTS = ((0.05, 0.90), (0.10, 0.80), (0.20, 0.60), (0.02, 0.97))
#: Distance from a constraint, in scaled units, that counts as being on it.
BOUND_TOLERANCE = 1e-6


class GarchConfig(Config):
    """GARCH(1,1) or GJR-GARCH(1,1), and the shortest training series it accepts."""

    kind: Literal["garch", "gjr-garch"]
    min_observations: Annotated[int, Field(ge=20)] = 250


class GarchFit(BaseModel):
    """Estimated parameters, in the units of the returns."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    config: GarchConfig
    n_observations: int
    mean: float
    omega: float
    alpha: float
    gamma: float
    beta: float
    persistence: float
    initial_variance: float
    log_likelihood: float
    at_bound: tuple[str, ...]

    def one_step(self, returns: FloatArray) -> FloatArray:
        """Variance forecasts for times ``0..n``; entry ``t`` uses ``returns[:t]`` only."""
        e = returns - self.mean
        news = np.where(e < 0.0, self.alpha + self.gamma, self.alpha) * e**2
        drive = np.concatenate([[self.initial_variance], self.omega + news])
        return _recursion(drive, self.beta)


def _recursion(drive: FloatArray, beta: float) -> FloatArray:
    """``y[t] = drive[t] + beta * y[t-1]``."""
    out: FloatArray = lfilter([1.0], [1.0, -beta], drive)
    return out


def _objective(theta: FloatArray, up: FloatArray, down: FloatArray) -> tuple[float, FloatArray]:
    """Mean negative log likelihood (up to a constant) and its gradient.

    ``theta`` is ``(omega, reaction to gains, reaction to losses, beta)``; ``up`` and ``down``
    hold the squared scaled returns of gains and losses, zero elsewhere.
    """
    omega, gain, loss, beta = theta
    news = omega + gain * up[:-1] + loss * down[:-1]
    s2 = _recursion(np.concatenate([[1.0], news]), beta)
    squares = up + down
    value = 0.5 * float(np.mean(np.log(s2) + squares / s2))
    weight = 0.5 * (1.0 - squares / s2) / s2
    zero = np.zeros(1)
    inputs = (np.ones(up.size - 1), up[:-1], down[:-1], s2[:-1])
    gradient = np.array(
        [float(np.mean(weight * _recursion(np.concatenate([zero, x]), beta))) for x in inputs]
    )
    return value, gradient


def fit_garch(returns: FloatArray, config: GarchConfig) -> GarchFit | NotComputable:
    """Fit the model to a training series, or say why that failed."""
    n = returns.size
    if n < config.min_observations:
        return NotComputable(
            reason=f"{n} training observations, fewer than min_observations "
            f"({config.min_observations})"
        )
    if np.ptp(returns) == 0.0:
        return NotComputable(reason="the training series is constant")
    mean, sd = float(returns.mean()), float(returns.std())
    u = (returns - mean) / sd
    up, down = np.where(u < 0.0, 0.0, u**2), np.where(u < 0.0, u**2, 0.0)
    if np.ptp(up + down) < 1e-12:
        return NotComputable(
            reason="the squared training returns do not vary, so the parameters are not identified"
        )
    symmetric = config.kind == "garch"

    def expand(x: FloatArray) -> FloatArray:
        return np.array([x[0], x[1], x[1], x[2]]) if symmetric else x

    def objective(x: FloatArray) -> tuple[float, FloatArray]:
        value, g = _objective(expand(x), up, down)
        return value, np.array([g[0], g[1] + g[2], g[3]]) if symmetric else g

    slopes = np.array([0.0, -1.0, -1.0] if symmetric else [0.0, -0.5, -0.5, -1.0])
    runs = []
    for reaction, beta in STARTS:
        reactions = [reaction] if symmetric else [reaction, reaction]
        runs.append(
            minimize(
                objective,
                np.array([1.0 - reaction - beta, *reactions, beta]),
                jac=True,
                method="SLSQP",
                bounds=[(MIN_OMEGA, 10.0)] + [(0.0, 1.0)] * (len(reactions) + 1),
                constraints={
                    "type": "ineq",
                    "fun": lambda x: MAX_PERSISTENCE + slopes @ x,
                    "jac": lambda x: slopes,
                },
                options={"maxiter": 500, "ftol": 1e-10},
            )
        )
    best = min(runs, key=lambda run: run.fun if math.isfinite(run.fun) else math.inf)
    if not best.success or not math.isfinite(best.fun):
        return NotComputable(reason=f"{config.kind} did not converge: {best.message}")
    omega, gain, loss, beta = (float(v) for v in expand(np.asarray(best.x)))
    persistence = (gain + loss) / 2.0 + beta
    distance = {
        "omega": omega - MIN_OMEGA,
        "alpha": gain,
        "alpha + gamma": loss,
        "beta": beta,
        "persistence": MAX_PERSISTENCE - persistence,
    }
    if symmetric:
        del distance["alpha + gamma"]
    return GarchFit(
        config=config,
        n_observations=n,
        mean=mean,
        omega=omega * sd**2,
        alpha=gain,
        gamma=loss - gain,
        beta=beta,
        persistence=persistence,
        initial_variance=sd**2,
        log_likelihood=-n * (float(best.fun) + math.log(sd) + 0.5 * math.log(2.0 * math.pi)),
        at_bound=tuple(name for name, gap in distance.items() if gap < BOUND_TOLERANCE),
    )
