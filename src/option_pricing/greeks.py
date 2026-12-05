"""Greeks: sensitivities of option prices to their inputs.

Three ways of computing them, each checked against the others in the tests:

1. Black–Scholes closed form (``bs_greeks``): delta, gamma, vega, theta, rho.
2. Heston by finite differences of the Carr–Madan FFT price (``heston_greeks``).
   The Fourier price is accurate to about 1e-7, so central differences with a
   0.2% spot bump are accurate to about five digits. Heston has no single volatility, so
   its vega is the sensitivity to the initial volatility sigma0 = sqrt(v0).
3. Monte Carlo by the pathwise method (``pathwise_delta``). Given the random
   path, S_T is proportional to S0 (in both models, ln S_T = ln S0 + terms that
   do not depend on S0), so dS_T/dS0 = S_T / S0 and

       delta = e^{-rT} E[ 1{S_T > K} S_T / S0 ]            (call)
       delta = -e^{-rT} E[ 1{S_T < K} S_T / S0 ]           (put)

   The estimator comes with a standard error from the same simulation as the
   price. Gamma has no pathwise estimator, because the payoff's derivative (an
   indicator) is not differentiable at K.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.stats import norm

from .black_scholes import OptionType, _d1_d2
from .fourier import carr_madan_fft
from .heston import HestonParams, heston_char_func
from .monte_carlo import MCResult, summarize


@dataclass(frozen=True)
class BSGreeks:
    """Black–Scholes Greeks. Theta is per year (dV/dt = -dV/dT); vega and rho are per unit
    (1.00 = 100 percentage points) of sigma and r."""

    delta: NDArray[np.float64]
    gamma: NDArray[np.float64]
    vega: NDArray[np.float64]
    theta: NDArray[np.float64]
    rho: NDArray[np.float64]


@dataclass(frozen=True)
class HestonGreeks:
    """Heston Greeks by finite differences. ``vega`` is dV/dsigma0 with sigma0 = sqrt(v0)."""

    delta: NDArray[np.float64]
    gamma: NDArray[np.float64]
    vega: NDArray[np.float64]


def bs_greeks(
    S0: ArrayLike,
    K: ArrayLike,
    T: float,
    r: float,
    sigma: float,
    q: float = 0.0,
    option_type: OptionType = "call",
) -> BSGreeks:
    """Closed-form Black–Scholes Greeks.

        delta_call = e^{-qT} N(d1),            delta_put = -e^{-qT} N(-d1)
        gamma      = e^{-qT} n(d1) / (S0 sigma sqrt(T))          (calls and puts)
        vega       = S0 e^{-qT} n(d1) sqrt(T)                     (calls and puts)
        theta_call = -S0 e^{-qT} n(d1) sigma / (2 sqrt(T))
                     - r K e^{-rT} N(d2) + q S0 e^{-qT} N(d1)
        theta_put  = -S0 e^{-qT} n(d1) sigma / (2 sqrt(T))
                     + r K e^{-rT} N(-d2) - q S0 e^{-qT} N(-d1)
        rho_call   = K T e^{-rT} N(d2),          rho_put = -K T e^{-rT} N(-d2)

    with n the standard normal density.
    """
    S0_arr = np.asarray(S0, dtype=float)
    K_arr = np.asarray(K, dtype=float)
    if T <= 0 or sigma <= 0:
        raise ValueError("T and sigma must be strictly positive")

    d1, d2 = _d1_d2(S0_arr, K_arr, T, r, sigma, q)
    disc_q, disc_r = np.exp(-q * T), np.exp(-r * T)
    pdf_d1 = norm.pdf(d1)

    gamma = disc_q * pdf_d1 / (S0_arr * sigma * np.sqrt(T))
    vega = S0_arr * disc_q * pdf_d1 * np.sqrt(T)
    decay = -S0_arr * disc_q * pdf_d1 * sigma / (2 * np.sqrt(T))

    if option_type == "call":
        delta = disc_q * norm.cdf(d1)
        theta = decay - r * K_arr * disc_r * norm.cdf(d2) + q * S0_arr * disc_q * norm.cdf(d1)
        rho = K_arr * T * disc_r * norm.cdf(d2)
    elif option_type == "put":
        delta = -disc_q * norm.cdf(-d1)
        theta = decay + r * K_arr * disc_r * norm.cdf(-d2) - q * S0_arr * disc_q * norm.cdf(-d1)
        rho = -K_arr * T * disc_r * norm.cdf(-d2)
    else:
        raise ValueError(f"option_type must be 'call' or 'put', got {option_type!r}")

    return BSGreeks(
        delta=np.asarray(delta, dtype=float),
        gamma=np.asarray(gamma, dtype=float),
        vega=np.asarray(vega, dtype=float),
        theta=np.asarray(theta, dtype=float),
        rho=np.asarray(rho, dtype=float),
    )


def heston_greeks(
    S0: float,
    K: ArrayLike,
    T: float,
    r: float,
    params: HestonParams,
    q: float = 0.0,
    option_type: OptionType = "call",
    spot_bump: float = 0.002,
    vol_bump: float = 0.005,
) -> HestonGreeks:
    """Heston delta, gamma and vega by central finite differences of the FFT price.

    spot_bump : relative bump h of S0, so S0 -> S0 (1 +/- h)
    vol_bump  : absolute bump of sigma0 = sqrt(v0)

        delta = [V(S0 + dS) - V(S0 - dS)] / (2 dS)
        gamma = [V(S0 + dS) - 2 V(S0) + V(S0 - dS)] / dS^2
        vega  = [V(sigma0 + dv) - V(sigma0 - dv)] / (2 dv)

    The truncation error of each formula is O(bump^2).
    """
    K_arr = np.asarray(K, dtype=float)

    def price(spot: float, p: HestonParams) -> NDArray[np.float64]:
        def cf(u: NDArray[np.complex128]) -> NDArray[np.complex128]:
            return heston_char_func(u, spot, T, r, p, q)

        return np.asarray(carr_madan_fft(cf, spot, K_arr, T, r, q, option_type), dtype=float)

    dS = spot_bump * S0
    up, mid, down = price(S0 + dS, params), price(S0, params), price(S0 - dS, params)
    delta = (up - down) / (2 * dS)
    gamma = (up - 2 * mid + down) / dS**2

    sigma0 = np.sqrt(params.v0)
    if sigma0 <= vol_bump:
        raise ValueError("vol_bump must be smaller than sqrt(v0)")

    def with_sigma0(s: float) -> HestonParams:
        return HestonParams(
            v0=s**2, kappa=params.kappa, theta=params.theta, xi=params.xi, rho=params.rho
        )

    vega = (
        price(S0, with_sigma0(sigma0 + vol_bump)) - price(S0, with_sigma0(sigma0 - vol_bump))
    ) / (2 * vol_bump)
    return HestonGreeks(delta=delta, gamma=gamma, vega=vega)


def pathwise_delta(
    S_T: NDArray[np.float64],
    S0: float,
    K: float,
    T: float,
    r: float,
    option_type: OptionType = "call",
    antithetic: bool = False,
    confidence: float = 0.95,
) -> MCResult:
    """Pathwise Monte Carlo delta from simulated terminal prices.

    ``S_T`` can come from any model in which S_T is proportional to S0 given the path,
    such as Black–Scholes (exact sampling) or Heston (``simulate_heston_terminal``).
    With ``antithetic=True``, path i and path i + n/2 must form an antithetic pair; the
    standard error is then computed on pair averages.
    """
    if option_type == "call":
        samples = np.exp(-r * T) * (S_T > K) * S_T / S0
    elif option_type == "put":
        samples = -np.exp(-r * T) * (S_T < K) * S_T / S0
    else:
        raise ValueError(f"option_type must be 'call' or 'put', got {option_type!r}")
    if antithetic:
        half = samples.size // 2
        samples = 0.5 * (samples[:half] + samples[half:])
    return summarize(samples, confidence)
