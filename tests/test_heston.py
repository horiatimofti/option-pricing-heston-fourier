"""Heston model parameters and characteristic function."""

import numpy as np
import pytest

from option_pricing.heston import HestonParams, heston_char_func

S0, T, r, q = 100.0, 1.0, 0.05, 0.02
# Base case: Feller condition fails (2*1.5*0.04 = 0.12 < 0.25), as it often does in fitted models.
P = HestonParams(v0=0.04, kappa=1.5, theta=0.04, xi=0.5, rho=-0.7)


def test_cf_at_zero_is_one():
    assert heston_char_func(0.0, S0, T, r, P, q) == pytest.approx(1.0)


def test_cf_martingale_condition():
    # phi(-i) = E[S_T] = S0 e^{(r-q)T}: the discounted stock is a Q-martingale.
    assert heston_char_func(-1j, S0, T, r, P, q).real == pytest.approx(S0 * np.exp((r - q) * T))


def test_cf_hermitian_and_bounded():
    u = np.linspace(-50, 50, 201)
    phi = heston_char_func(u, S0, T, r, P, q)
    np.testing.assert_allclose(phi, np.conj(heston_char_func(-u, S0, T, r, P, q)), atol=1e-12)
    assert np.all(np.abs(phi) <= 1 + 1e-12)


def test_cf_long_maturity_stays_continuous():
    # The "little Heston trap": the original formula jumps branch for long T.
    u = np.linspace(0.01, 40, 4000)
    phi = heston_char_func(u, S0, 10.0, r, HestonParams(0.04, 0.5, 0.04, 1.0, -0.9), q)
    assert np.max(np.abs(np.diff(phi))) < 0.05


def test_parameter_validation_and_feller():
    assert not P.feller_satisfied()
    assert HestonParams(v0=0.04, kappa=2.0, theta=0.04, xi=0.3, rho=-0.5).feller_satisfied()
    with pytest.raises(ValueError):
        HestonParams(v0=0.04, kappa=1.5, theta=0.04, xi=0.5, rho=1.0)
