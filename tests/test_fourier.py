"""Fourier pricing of Heston options: Carr–Madan FFT vs direct integration."""

import numpy as np

from option_pricing.black_scholes import bs_price
from option_pricing.fourier import carr_madan_fft, fourier_price_quad
from option_pricing.heston import HestonParams, heston_char_func

S0, T, r, q = 100.0, 1.0, 0.05, 0.02
# Base case: Feller condition fails (2*1.5*0.04 = 0.12 < 0.25), as it often does in fitted models.
P = HestonParams(v0=0.04, kappa=1.5, theta=0.04, xi=0.5, rho=-0.7)
STRIKES = np.linspace(70, 130, 13)


def cf(u):
    return heston_char_func(u, S0, T, r, P, q)


def test_fft_matches_direct_integration():
    fft = carr_madan_fft(cf, S0, STRIKES, T, r, q)
    ref = fourier_price_quad(cf, S0, STRIKES, T, r, q)
    np.testing.assert_allclose(fft, ref, atol=1e-4)


def test_reduces_to_black_scholes_when_vol_of_vol_vanishes():
    # With xi -> 0 and v0 = theta, variance stays at theta: Black–Scholes with sigma = sqrt(theta).
    # With rho != 0 the gap shrinks only linearly in xi (about 0.3 * xi here), so xi must be tiny.
    flat = HestonParams(v0=0.04, kappa=1.5, theta=0.04, xi=1e-4, rho=-0.7)

    def cf_flat(u):
        return heston_char_func(u, S0, T, r, flat, q)

    bs = bs_price(S0, STRIKES, T, r, 0.2, q)
    np.testing.assert_allclose(fourier_price_quad(cf_flat, S0, STRIKES, T, r, q), bs, atol=5e-4)
    np.testing.assert_allclose(carr_madan_fft(cf_flat, S0, STRIKES, T, r, q), bs, atol=5e-4)


def test_put_call_parity_and_no_arbitrage_bounds():
    call = carr_madan_fft(cf, S0, STRIKES, T, r, q, "call")
    put = carr_madan_fft(cf, S0, STRIKES, T, r, q, "put")
    np.testing.assert_allclose(
        call - put, S0 * np.exp(-q * T) - STRIKES * np.exp(-r * T), atol=1e-10
    )
    assert np.all(call >= np.maximum(S0 * np.exp(-q * T) - STRIKES * np.exp(-r * T), 0) - 1e-3)
    assert np.all(np.diff(call) < 0)  # call prices fall as the strike rises


def test_negative_correlation_gives_downward_skew():
    from option_pricing.implied_vol import implied_vol

    call = carr_madan_fft(cf, S0, [80.0, 120.0], T, r, q)
    iv_low = implied_vol(float(call[0]), S0, 80.0, T, r, q)
    iv_high = implied_vol(float(call[1]), S0, 120.0, T, r, q)
    assert iv_low > iv_high
