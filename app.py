"""Interactive demo. Run with:  uv run streamlit run app.py

Black–Scholes tab: analytical price vs Monte Carlo.
Heston tab: Carr–Madan FFT vs Monte Carlo on the same model, and the implied-vol smile.
"""

from typing import cast

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from option_pricing import bs_mc_price, bs_price
from option_pricing.black_scholes import OptionType
from option_pricing.fourier import carr_madan_fft
from option_pricing.greeks import bs_greeks, heston_greeks, pathwise_delta
from option_pricing.heston import HestonParams, heston_char_func
from option_pricing.heston_mc import heston_mc_price, simulate_heston_terminal
from option_pricing.implied_vol import implied_vol

st.set_page_config(page_title="Option Pricing: BS & Heston", layout="wide")
st.title("Option pricing — Black–Scholes and Heston")

with st.sidebar:
    st.header("Market & contract")
    S0 = st.number_input("Spot S₀", value=100.0, min_value=0.01)
    K = st.number_input("Strike K", value=100.0, min_value=0.01)
    T = st.number_input("Maturity T (years)", value=1.0, min_value=0.01)
    r = st.number_input("Risk-free rate r", value=0.05, step=0.005, format="%.4f")
    q = st.number_input("Dividend yield q", value=0.0, step=0.005, format="%.4f")
    sigma = st.number_input("Volatility σ", value=0.20, min_value=0.001, step=0.01)
    option_type = cast(OptionType, st.radio("Option", ["call", "put"], horizontal=True))
    st.header("Monte Carlo")
    n_paths = st.select_slider("Paths", [1_000, 10_000, 100_000, 1_000_000], value=100_000)
    antithetic = st.checkbox("Antithetic variates")
    seed = st.number_input("Seed", value=42, step=1)

    st.header("Heston")
    v0 = st.number_input(
        "Initial variance v₀", value=0.04, min_value=0.0, step=0.005, format="%.4f"
    )
    kappa = st.number_input("Mean reversion κ", value=1.5, min_value=0.01, step=0.1)
    theta = st.number_input(
        "Long-run variance θ", value=0.04, min_value=0.001, step=0.005, format="%.4f"
    )
    xi = st.number_input("Vol of vol ξ", value=0.5, min_value=0.001, step=0.05)
    rho = st.slider("Spot–vol correlation ρ", -0.99, 0.99, -0.7, 0.01)
    n_steps = st.select_slider("MC time steps", [10, 25, 50, 100, 200], value=100)

tab_bs, tab_heston = st.tabs(["Black–Scholes", "Heston"])

with tab_bs:
    exact = float(bs_price(S0, K, T, r, sigma, q, option_type))
    mc = bs_mc_price(S0, K, T, r, sigma, q, option_type, n_paths, antithetic, int(seed))
    lo, hi = mc.ci

    c1, c2, c3 = st.columns(3)
    c1.metric("Analytical", f"{exact:.4f}")
    c2.metric("Monte Carlo", f"{mc.price:.4f}", f"{mc.price - exact:+.4f} vs analytical")
    c3.metric("95% CI", f"[{lo:.4f}, {hi:.4f}]", f"SE {mc.std_error:.4f}", delta_color="off")

    g = bs_greeks(S0, K, T, r, sigma, q, option_type)
    g1, g2, g3, g4, g5 = st.columns(5)
    g1.metric("Delta", f"{float(g.delta):.4f}")
    g2.metric("Gamma", f"{float(g.gamma):.4f}")
    g3.metric("Vega (per 1% vol)", f"{float(g.vega) / 100:.4f}")
    g4.metric("Theta (per day)", f"{float(g.theta) / 365:.4f}")
    g5.metric("Rho (per 1% rate)", f"{float(g.rho) / 100:.4f}")

    left, right = st.columns(2)

    with left:
        st.subheader("Price across strikes")
        strikes = np.linspace(0.5 * S0, 1.5 * S0, 101)
        fig = go.Figure(
            go.Scatter(
                x=strikes, y=bs_price(S0, strikes, T, r, sigma, q, option_type), name="Analytical"
            )
        )
        fig.add_vline(x=S0, line_dash="dot", annotation_text="S₀")
        fig.update_layout(xaxis_title="Strike", yaxis_title="Price", height=400)
        st.plotly_chart(fig, use_container_width=True)

    with right:
        st.subheader("Monte Carlo convergence")
        ns = np.unique(np.logspace(2, np.log10(max(n_paths, 1000)), 20).astype(int))
        rows = [
            bs_mc_price(S0, K, T, r, sigma, q, option_type, int(n), antithetic, int(seed))
            for n in ns
        ]
        df = pd.DataFrame(
            {
                "n": ns,
                "price": [x.price for x in rows],
                "lo": [x.ci[0] for x in rows],
                "hi": [x.ci[1] for x in rows],
            }
        )
        fig = go.Figure(
            [
                go.Scatter(x=df.n, y=df.hi, line_width=0, showlegend=False),
                go.Scatter(x=df.n, y=df.lo, fill="tonexty", line_width=0, name="95% CI"),
                go.Scatter(x=df.n, y=df.price, mode="lines+markers", name="MC estimate"),
            ]
        )
        fig.add_hline(y=exact, line_dash="dash", annotation_text="Analytical")
        fig.update_layout(
            xaxis_type="log", xaxis_title="Number of paths", yaxis_title="Price", height=400
        )
        st.plotly_chart(fig, use_container_width=True)

with tab_heston:
    params = HestonParams(v0=v0, kappa=kappa, theta=theta, xi=xi, rho=rho)

    def cf(u):
        return heston_char_func(u, S0, T, r, params, q)

    fft_price = float(carr_madan_fft(cf, S0, K, T, r, q, option_type))
    h_mc = heston_mc_price(
        S0, K, T, r, params, q, option_type, min(n_paths, 200_000), n_steps, antithetic, int(seed)
    )
    lo, hi = h_mc.ci

    c1, c2, c3 = st.columns(3)
    c1.metric("Fourier (Carr–Madan FFT)", f"{fft_price:.4f}")
    c2.metric("Monte Carlo", f"{h_mc.price:.4f}", f"{h_mc.price - fft_price:+.4f} vs Fourier")
    c3.metric("95% CI", f"[{lo:.4f}, {hi:.4f}]", f"SE {h_mc.std_error:.4f}", delta_color="off")
    S_T = simulate_heston_terminal(
        S0, T, r, params, q, min(n_paths, 200_000), n_steps, antithetic, int(seed)
    )
    mc_delta = pathwise_delta(S_T, S0, K, T, r, option_type, antithetic)
    g1, g2, g3, g4 = st.columns(4)
    if params.v0 > 1e-4:
        hg = heston_greeks(S0, K, T, r, params, q, option_type)
        g1.metric("Delta (FFT)", f"{float(hg.delta):.4f}")
        g2.metric("Gamma (FFT)", f"{float(hg.gamma):.4f}")
        g3.metric("Vega to √v₀ (per 1% vol)", f"{float(hg.vega) / 100:.4f}")
    g4.metric(
        "Delta (pathwise MC)",
        f"{mc_delta.price:.4f}",
        f"SE {mc_delta.std_error:.4f}",
        delta_color="off",
    )
    feller = "satisfied" if params.feller_satisfied() else "violated: v_t can hit zero"
    st.caption(
        f"Feller condition 2κθ > ξ²: {feller}. Monte Carlo is capped at 200,000 paths "
        "here to keep the app responsive."
    )

    left, right = st.columns(2)

    with left:
        st.subheader("Implied-volatility smile")
        strikes = np.linspace(0.7 * S0, 1.4 * S0, 57)
        calls = carr_madan_fft(cf, S0, strikes, T, r, q, "call")
        ivs = [implied_vol(float(c), S0, k, T, r, q) for c, k in zip(calls, strikes, strict=True)]
        fig = go.Figure(go.Scatter(x=strikes, y=ivs, name="Heston"))
        fig.add_hline(y=np.sqrt(theta), line_dash="dash", annotation_text="√θ (flat BS)")
        fig.update_layout(
            xaxis_title="Strike",
            yaxis_title="Implied volatility",
            yaxis_tickformat=".0%",
            height=400,
        )
        st.plotly_chart(fig, use_container_width=True)

    with right:
        st.subheader("Monte Carlo vs Fourier across time steps")
        steps = [10, 25, 50, 100, 200]
        runs = [
            heston_mc_price(S0, K, T, r, params, q, option_type, 50_000, s, True, int(seed))
            for s in steps
        ]
        fig = go.Figure(
            [
                go.Scatter(x=steps, y=[x.ci[1] for x in runs], line_width=0, showlegend=False),
                go.Scatter(
                    x=steps, y=[x.ci[0] for x in runs], fill="tonexty", line_width=0, name="95% CI"
                ),
                go.Scatter(
                    x=steps,
                    y=[x.price for x in runs],
                    mode="lines+markers",
                    name="MC estimate (50k antithetic paths)",
                ),
            ]
        )
        fig.add_hline(y=fft_price, line_dash="dash", annotation_text="Fourier")
        fig.update_layout(
            xaxis_type="log", xaxis_title="Time steps", yaxis_title="Price", height=400
        )
        st.plotly_chart(fig, use_container_width=True)
