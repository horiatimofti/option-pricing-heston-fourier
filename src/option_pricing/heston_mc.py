"""Monte Carlo pricing under Heston with a full-truncation Euler scheme.

Unlike Black–Scholes, S_T cannot be sampled exactly: the variance path has to
be simulated in time steps of length dt = T / n_steps. Each step, with
v+ = max(v, 0),

    ln S <- ln S + (r - q - v+/2) dt + sqrt(v+ dt) Z1
    v    <- v + kappa (theta - v+) dt + xi sqrt(v+ dt) Z2
    Z2   =  rho Z1 + sqrt(1 - rho^2) Z3,      Z1, Z3 independent N(0, 1)

The Euler step can push v below zero, especially when the Feller condition
fails. "Full truncation" (Lord, Koekkoek and van Dijk, 2010) lets v go negative
but uses v+ wherever v enters the drift or the diffusion. Of the simple
fixes, it has been found to give the smallest bias.

The estimator therefore has two kinds of error:
  * statistical error, reported as the standard error (shrinks like 1/sqrt(n));
  * discretisation bias from the time step (shrinks as n_steps grows), which
    the standard error does NOT capture. Comparing with the Fourier price
    measures it.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import overload

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .black_scholes import OptionType
from .heston import HestonParams
from .monte_carlo import MCResult, payoff, summarize


def simulate_heston_terminal(
    S0: float,
    T: float,
    r: float,
    params: HestonParams,
    q: float = 0.0,
    n_paths: int = 100_000,
    n_steps: int = 200,
    antithetic: bool = False,
    seed: int | None = None,
) -> np.ndarray:
    """Simulate S_T on ``n_paths`` paths.

    With ``antithetic=True`` the first half of the paths uses draws (Z1, Z3)
    and the second half uses (-Z1, -Z3); path i and path i + n_paths//2 form
    a pair.
    """
    rng = np.random.default_rng(seed)
    kappa, theta, xi, rho = params.kappa, params.theta, params.xi, params.rho
    dt = T / n_steps
    n_draw = n_paths // 2 if antithetic else n_paths
    n_total = 2 * n_draw if antithetic else n_draw

    log_s = np.full(n_total, np.log(S0))
    v = np.full(n_total, params.v0)
    sqrt_one_minus_rho2 = np.sqrt(1 - rho**2)

    for _ in range(n_steps):
        z1 = rng.standard_normal(n_draw)
        z3 = rng.standard_normal(n_draw)
        if antithetic:
            z1 = np.concatenate([z1, -z1])
            z3 = np.concatenate([z3, -z3])
        z2 = rho * z1 + sqrt_one_minus_rho2 * z3

        v_pos = np.maximum(v, 0.0)
        sqrt_v_dt = np.sqrt(v_pos * dt)
        log_s += (r - q - 0.5 * v_pos) * dt + sqrt_v_dt * z1
        v += kappa * (theta - v_pos) * dt + xi * sqrt_v_dt * z2

    return np.exp(log_s)


@overload
def heston_mc_price(
    S0: float,
    K: float,
    T: float,
    r: float,
    params: HestonParams,
    q: float = 0.0,
    option_type: OptionType = "call",
    n_paths: int = 100_000,
    n_steps: int = 200,
    antithetic: bool = False,
    seed: int | None = None,
    confidence: float = 0.95,
) -> MCResult: ...


@overload
def heston_mc_price(
    S0: float,
    K: NDArray[np.floating] | Sequence[float],
    T: float,
    r: float,
    params: HestonParams,
    q: float = 0.0,
    option_type: OptionType = "call",
    n_paths: int = 100_000,
    n_steps: int = 200,
    antithetic: bool = False,
    seed: int | None = None,
    confidence: float = 0.95,
) -> list[MCResult]: ...


def heston_mc_price(
    S0: float,
    K: ArrayLike,
    T: float,
    r: float,
    params: HestonParams,
    q: float = 0.0,
    option_type: OptionType = "call",
    n_paths: int = 100_000,
    n_steps: int = 200,
    antithetic: bool = False,
    seed: int | None = None,
    confidence: float = 0.95,
) -> MCResult | list[MCResult]:
    """Monte Carlo price(s) of European options under Heston.

    A scalar ``K`` returns one MCResult; an array returns one per strike, all
    computed from the same simulated paths.
    """
    S_T = simulate_heston_terminal(S0, T, r, params, q, n_paths, n_steps, antithetic, seed)
    discount = np.exp(-r * T)
    strikes = np.atleast_1d(np.asarray(K, dtype=float))

    results = []
    for strike in strikes:
        samples = discount * payoff(S_T, strike, option_type)
        if antithetic:  # average each pair so the standard error is computed on i.i.d. pairs
            half = samples.size // 2
            samples = 0.5 * (samples[:half] + samples[half:])
        results.append(summarize(samples, confidence))

    return results[0] if np.ndim(K) == 0 else results
