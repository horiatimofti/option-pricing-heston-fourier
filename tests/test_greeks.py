"""Greeks: closed form vs finite differences, Heston vs its Black–Scholes limit, and
pathwise Monte Carlo vs exact values."""

import numpy as np
import pytest

from option_pricing.black_scholes import bs_price, bs_vega
from option_pricing.fourier import carr_madan_fft
from option_pricing.greeks import bs_greeks, heston_greeks, pathwise_delta
from option_pricing.heston import HestonParams, heston_char_func
from option_pricing.heston_mc import simulate_heston_terminal

S0, T, r, q, sigma = 100.0, 1.0, 0.05, 0.02, 0.2
STRIKES = np.array([80.0, 100.0, 120.0])
P = HestonParams(v0=0.04, kappa=1.5, theta=0.04, xi=0.5, rho=-0.7)


# --- Black–Scholes closed form ------------------------------------------------------------


@pytest.mark.parametrize("option_type", ["call", "put"])
def test_bs_greeks_match_finite_differences(option_type):
    g = bs_greeks(S0, STRIKES, T, r, sigma, q, option_type)

    def v(s0=S0, t=T, rate=r, vol=sigma):
        return bs_price(s0, STRIKES, t, rate, vol, q, option_type)

    def central(**kw):
        (name, x), h = next(iter(kw.items())), 1e-4
        return (v(**{name: x + h}) - v(**{name: x - h})) / (2 * h)

    hg = 1e-2  # gamma: second difference, so a larger step keeps rounding error small
    np.testing.assert_allclose(g.delta, central(s0=S0), atol=1e-7)
    np.testing.assert_allclose(
        g.gamma, (v(s0=S0 + hg) - 2 * v() + v(s0=S0 - hg)) / hg**2, atol=1e-6
    )
    np.testing.assert_allclose(g.vega, central(vol=sigma), atol=1e-5)
    np.testing.assert_allclose(g.theta, -central(t=T), atol=1e-5)
    np.testing.assert_allclose(g.rho, central(rate=r), atol=1e-5)


def test_bs_greeks_call_put_relations():
    c = bs_greeks(S0, STRIKES, T, r, sigma, q, "call")
    p = bs_greeks(S0, STRIKES, T, r, sigma, q, "put")
    np.testing.assert_allclose(c.delta - p.delta, np.exp(-q * T))
    np.testing.assert_allclose(c.gamma, p.gamma)
    np.testing.assert_allclose(c.vega, p.vega)
    np.testing.assert_allclose(c.rho - p.rho, STRIKES * T * np.exp(-r * T))
    np.testing.assert_allclose(c.vega, bs_vega(S0, STRIKES, T, r, sigma, q))


# --- Heston by finite differences -----------------------------------------------------------


def test_heston_greeks_reduce_to_black_scholes():
    # xi -> 0 with v0 = theta: Heston is Black–Scholes with sigma = sqrt(theta).
    flat = HestonParams(v0=0.04, kappa=1.5, theta=0.04, xi=1e-4, rho=-0.7)
    h = heston_greeks(S0, STRIKES, T, r, flat, q)
    bs = bs_greeks(S0, STRIKES, T, r, 0.2, q)
    np.testing.assert_allclose(h.delta, bs.delta, atol=1e-4)
    np.testing.assert_allclose(h.gamma, bs.gamma, atol=1e-4)
    # Only the initial variance is bumped, and it decays towards theta at speed kappa, so the
    # Heston vega is the Black–Scholes vega scaled by (1 - e^{-kappa T}) / (kappa T).
    scale = (1 - np.exp(-flat.kappa * T)) / (flat.kappa * T)
    np.testing.assert_allclose(h.vega, scale * bs.vega, rtol=1e-3)


def test_heston_greeks_call_put_relations_and_signs():
    c = heston_greeks(S0, STRIKES, T, r, P, q, "call")
    p = heston_greeks(S0, STRIKES, T, r, P, q, "put")
    np.testing.assert_allclose(c.delta - p.delta, np.exp(-q * T), atol=1e-6)
    np.testing.assert_allclose(c.gamma, p.gamma, atol=1e-6)
    np.testing.assert_allclose(c.vega, p.vega, atol=1e-6)
    assert np.all((c.delta > 0) & (c.delta < 1)) and np.all(c.gamma > 0) and np.all(c.vega > 0)


def test_heston_delta_matches_fft_with_small_bump():
    def price(spot):
        return carr_madan_fft(
            lambda u: heston_char_func(u, spot, T, r, P, q), spot, STRIKES, T, r, q
        )

    fine = (price(S0 + 0.01) - price(S0 - 0.01)) / 0.02
    np.testing.assert_allclose(heston_greeks(S0, STRIKES, T, r, P, q).delta, fine, atol=1e-4)


# --- Pathwise Monte Carlo delta ------------------------------------------------------------


@pytest.mark.parametrize("option_type", ["call", "put"])
def test_pathwise_delta_black_scholes(option_type):
    rng = np.random.default_rng(5)
    z = rng.standard_normal(200_000)
    z = np.concatenate([z, -z])
    S_T = S0 * np.exp((r - q - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * z)
    exact = bs_greeks(S0, 100.0, T, r, sigma, q, option_type).delta
    res = pathwise_delta(S_T, S0, 100.0, T, r, option_type, antithetic=True)
    assert abs(res.price - float(exact)) < 4 * res.std_error


@pytest.mark.parametrize("option_type", ["call", "put"])
def test_pathwise_delta_heston(option_type):
    S_T = simulate_heston_terminal(
        S0, T, r, P, q, n_paths=200_000, n_steps=200, antithetic=True, seed=9
    )
    exact = heston_greeks(S0, 100.0, T, r, P, q, option_type).delta
    res = pathwise_delta(S_T, S0, 100.0, T, r, option_type, antithetic=True)
    # 4 standard errors plus a small allowance for time-discretisation bias
    assert abs(res.price - float(exact)) < 4 * res.std_error + 2e-3
