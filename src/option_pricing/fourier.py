"""Fourier pricing of European options from a characteristic function.

Two independent methods are implemented so that each can check the other:

1. ``carr_madan_fft`` (Carr and Madan, 1999). The call price as a function of
   log-strike k = ln K is not integrable (it tends to S0 e^{-qT} as k -> -inf),
   so it is damped by e^{alpha k} first. The damped price has a Fourier
   transform in closed form,

       psi(v) = e^{-rT} phi(v - (alpha + 1) i) / (alpha^2 + alpha - v^2 + i (2 alpha + 1) v),

   and inverting it on an evenly spaced grid is a single FFT, which prices a
   whole grid of N strikes at once:

       C(k_j) ~ e^{-alpha k_j} / pi * sum_m e^{-i v_m k_j} psi(v_m) eta w_m

   with v_m = m eta, log-strike spacing lambda = 2 pi / (N eta), and
   Simpson weights w_m. Prices at the requested strikes are interpolated from
   the grid with a cubic spline.

2. ``fourier_price_quad`` (Gil-Pelaez inversion). Writes the call as
   C = S0 e^{-qT} P1 - K e^{-rT} P2, where P1 and P2 are exercise
   probabilities under two measures, each recovered from phi by one
   numerical integral. It uses no damping and no FFT grid, so agreement
   with (1) is a genuine check of the FFT discretisation.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike
from scipy.integrate import quad
from scipy.interpolate import CubicSpline

from .black_scholes import OptionType

CharFunc = Callable[[np.ndarray], np.ndarray]


def _to_put(call: np.ndarray, S0, K, T, r, q) -> np.ndarray:
    """Put–call parity: P = C - S0 e^{-qT} + K e^{-rT}."""
    return call - S0 * np.exp(-q * T) + K * np.exp(-r * T)


def carr_madan_fft(
    char_func: CharFunc,
    S0: float,
    K: ArrayLike,
    T: float,
    r: float,
    q: float = 0.0,
    option_type: OptionType = "call",
    alpha: float = 1.5,
    N: int = 4096,
    eta: float = 0.25,
) -> np.ndarray:
    """European option prices at strikes ``K`` by the Carr–Madan FFT.

    alpha : damping exponent. Needs E[S_T^(alpha+1)] < inf; 1.5 is standard.
    N     : number of FFT points (a power of two).
    eta   : spacing of the integration grid in v. The log-strike spacing is
            lambda = 2 pi / (N eta), so a finer eta means a coarser strike grid.
    """
    K = np.asarray(K, dtype=float)
    lam = 2 * np.pi / (N * eta)
    b = 0.5 * N * lam  # log-strikes run over [-b, b) around ln S0
    v = eta * np.arange(N)

    psi = (
        np.exp(-r * T)
        * char_func(v - (alpha + 1) * 1j)
        / (alpha**2 + alpha - v**2 + 1j * (2 * alpha + 1) * v)
    )

    # Simpson's rule weights: (1/3)(1, 4, 2, 4, ..., 2, 4)
    simpson = (3 + (-1) ** np.arange(1, N + 1)) / 3.0
    simpson[0] = 1.0 / 3.0

    k0 = np.log(S0) - b  # centre the log-strike grid on the spot
    x = np.exp(-1j * k0 * v) * psi * eta * simpson
    k_grid = k0 + lam * np.arange(N)
    call_grid = np.exp(-alpha * k_grid) / np.pi * np.fft.fft(x).real

    # The grid is spaced lambda ~ 0.006 in log-strike; cubic interpolation keeps the
    # interpolation error far below the FFT's own error (linear would add ~1e-3).
    lnK = np.log(K)
    window = (k_grid > lnK.min() - 0.5) & (k_grid < lnK.max() + 0.5)
    call = CubicSpline(k_grid[window], call_grid[window])(lnK)
    if option_type == "call":
        return call
    if option_type == "put":
        return _to_put(call, S0, K, T, r, q)
    raise ValueError(f"option_type must be 'call' or 'put', got {option_type!r}")


def fourier_price_quad(
    char_func: CharFunc,
    S0: float,
    K: ArrayLike,
    T: float,
    r: float,
    q: float = 0.0,
    option_type: OptionType = "call",
    upper: float = 200.0,
) -> np.ndarray:
    """European option prices by Gil-Pelaez inversion with adaptive quadrature.

    Slow (two integrals per strike) but free of FFT grid and damping choices,
    so it serves as the reference price in tests and the accuracy study.

        P2 = 1/2 + 1/pi int_0^inf Re[ e^{-iu ln K} phi(u) / (iu) ] du
        P1 = 1/2 + 1/pi int_0^inf Re[ e^{-iu ln K} phi(u - i) / (iu phi(-i)) ] du
    """
    K = np.atleast_1d(np.asarray(K, dtype=float))
    phi_minus_i = char_func(np.array(-1j))  # = E[S_T] = S0 e^{(r-q)T}

    calls = np.empty_like(K)
    for j, strike in enumerate(K):
        lnK = np.log(strike)

        def p1_integrand(u: float, lnK: float = lnK) -> float:
            val = np.exp(-1j * u * lnK) * char_func(np.array(u - 1j)) / (1j * u * phi_minus_i)
            return float(val.real)

        def p2_integrand(u: float, lnK: float = lnK) -> float:
            val = np.exp(-1j * u * lnK) * char_func(np.array(u + 0j)) / (1j * u)
            return float(val.real)

        P1 = 0.5 + quad(p1_integrand, 1e-10, upper, limit=500)[0] / np.pi
        P2 = 0.5 + quad(p2_integrand, 1e-10, upper, limit=500)[0] / np.pi
        calls[j] = S0 * np.exp(-q * T) * P1 - strike * np.exp(-r * T) * P2

    if option_type == "call":
        return calls
    if option_type == "put":
        return _to_put(calls, S0, K, T, r, q)
    raise ValueError(f"option_type must be 'call' or 'put', got {option_type!r}")
