"""Heston Monte Carlo, checked against the Fourier price of the same model."""

import numpy as np
import pytest

from option_pricing.black_scholes import OptionType
from option_pricing.fourier import fourier_price_quad
from option_pricing.heston import HestonParams, heston_char_func
from option_pricing.heston_mc import heston_mc_price, simulate_heston_terminal

S0, T, r, q = 100.0, 1.0, 0.05, 0.02
P = HestonParams(v0=0.04, kappa=1.5, theta=0.04, xi=0.5, rho=-0.7)


def reference(K, option_type: OptionType = "call"):
    return fourier_price_quad(
        lambda u: heston_char_func(u, S0, T, r, P, q), S0, K, T, r, q, option_type
    )


def test_forward_is_matched():
    S_T = simulate_heston_terminal(S0, T, r, P, q, n_paths=200_000, n_steps=100, seed=7)
    se = S_T.std(ddof=1) / np.sqrt(S_T.size)
    assert abs(S_T.mean() - S0 * np.exp((r - q) * T)) < 4 * se


@pytest.mark.parametrize("option_type", ["call", "put"])
@pytest.mark.parametrize("antithetic", [False, True])
def test_mc_agrees_with_fourier(option_type, antithetic):
    strikes = np.array([90.0, 100.0, 110.0])
    ref = reference(strikes, option_type)
    res = heston_mc_price(
        S0,
        strikes,
        T,
        r,
        P,
        q,
        option_type,
        n_paths=200_000,
        n_steps=200,
        antithetic=antithetic,
        seed=11,
    )
    for x, exact in zip(res, ref, strict=True):
        # 4 standard errors plus a small allowance for time-discretisation bias
        assert abs(x.price - exact) < 4 * x.std_error + 0.02


def test_scalar_strike_returns_single_result():
    res = heston_mc_price(S0, 100.0, T, r, P, q, n_paths=1_000, n_steps=10, seed=0)
    assert res.n_paths == 1_000


def test_antithetic_reduces_standard_error():
    plain = heston_mc_price(S0, 100.0, T, r, P, q, n_paths=100_000, n_steps=50, seed=3)
    anti = heston_mc_price(
        S0, 100.0, T, r, P, q, n_paths=100_000, n_steps=50, antithetic=True, seed=3
    )
    assert anti.std_error < plain.std_error
