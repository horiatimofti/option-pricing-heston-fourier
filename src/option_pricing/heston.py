"""Heston stochastic-volatility model: parameters and characteristic function.

Risk-neutral dynamics:

    dS_t = (r - q) S_t dt + sqrt(v_t) S_t dW_t^S
    dv_t = kappa (theta - v_t) dt + xi sqrt(v_t) dW_t^v
    d<W^S, W^v>_t = rho dt

Parameters: v0 (initial variance), kappa (mean-reversion speed), theta
(long-run variance), xi (vol of vol), rho (spot–vol correlation).
The Feller condition 2 kappa theta > xi^2 keeps v_t strictly positive.

Pricing methods built on this module:
  * fourier.py     Carr–Madan (1999) FFT, plus a slower direct-integration
                   price used as an independent check
  * heston_mc.py   Monte Carlo with a full-truncation Euler scheme
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True)
class HestonParams:
    v0: float
    kappa: float
    theta: float
    xi: float
    rho: float

    def __post_init__(self) -> None:
        if self.v0 < 0 or self.theta <= 0 or self.kappa <= 0 or self.xi <= 0:
            raise ValueError("need v0 >= 0 and kappa, theta, xi > 0")
        if not -1 < self.rho < 1:
            raise ValueError("rho must lie strictly between -1 and 1")

    def feller_satisfied(self) -> bool:
        return 2 * self.kappa * self.theta > self.xi**2


def heston_char_func(
    u: ArrayLike,
    S0: float,
    T: float,
    r: float,
    params: HestonParams,
    q: float = 0.0,
) -> NDArray[np.complex128]:
    """Characteristic function of ln S_T under Q:  phi(u) = E[exp(i u ln S_T)].

    ``u`` may be complex (Carr–Madan evaluates phi at v - (alpha + 1) i).

    Uses the formulation of Albrecher, Mayer, Schoutens and Tistaert (2007),
    "The little Heston trap". Heston's original formula contains a complex
    logarithm that jumps branch for long maturities, giving wrong prices; this
    algebraically equivalent form stays on the principal branch.

        d = sqrt((rho xi i u - kappa)^2 + xi^2 (i u + u^2))
        g = (kappa - rho xi i u - d) / (kappa - rho xi i u + d)

        C = kappa theta / xi^2 [ (kappa - rho xi i u - d) T
                                 - 2 ln((1 - g e^{-dT}) / (1 - g)) ]
        D = (kappa - rho xi i u - d) / xi^2 * (1 - e^{-dT}) / (1 - g e^{-dT})

        phi(u) = exp(i u (ln S0 + (r - q) T) + C + D v0)
    """
    u = np.asarray(u, dtype=complex)
    kappa, theta, xi, rho, v0 = params.kappa, params.theta, params.xi, params.rho, params.v0

    iu = 1j * u
    beta = kappa - rho * xi * iu
    d = np.sqrt(beta**2 + xi**2 * (iu + u**2))
    g = (beta - d) / (beta + d)
    exp_dT = np.exp(-d * T)

    C = kappa * theta / xi**2 * ((beta - d) * T - 2.0 * np.log((1 - g * exp_dT) / (1 - g)))
    D = (beta - d) / xi**2 * (1 - exp_dT) / (1 - g * exp_dT)
    return np.exp(iu * (np.log(S0) + (r - q) * T) + C + D * v0)
