"""Regenerate every figure and results table shown in the README.

    uv run python scripts/make_figures.py

Figures go to reports/figures/. Tables are written into README.md between
<!-- results:NAME:start --> and <!-- results:NAME:end --> markers, so no number
in the README is typed by hand.
"""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import TypedDict

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

from option_pricing import bs_mc_price, bs_price
from option_pricing.black_scholes import OptionType
from option_pricing.fourier import carr_madan_fft, fourier_price_quad
from option_pricing.greeks import bs_greeks, heston_greeks, pathwise_delta
from option_pricing.heston import HestonParams, heston_char_func
from option_pricing.heston_mc import heston_mc_price, simulate_heston_terminal
from option_pricing.implied_vol import implied_vol

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "reports" / "figures"
README = ROOT / "README.md"


class Case(TypedDict):
    S0: float
    K: float
    T: float
    r: float
    sigma: float
    q: float
    option_type: OptionType


# Base case used throughout: at-the-money one-year call.
BASE: Case = {
    "S0": 100.0,
    "K": 100.0,
    "T": 1.0,
    "r": 0.05,
    "sigma": 0.20,
    "q": 0.0,
    "option_type": "call",
}

# Heston base case: equity-like skew; the Feller condition fails (2*1.5*0.04 < 0.5^2).
H_MKT = {"S0": 100.0, "T": 1.0, "r": 0.05, "q": 0.0}
H_PARAMS = HestonParams(v0=0.04, kappa=1.5, theta=0.04, xi=0.5, rho=-0.7)

# Palette (validated categorical slots 1–2) and recessive ink for axes/reference lines.
BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, INK_MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"

mpl.rcParams.update(
    {
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.edgecolor": INK_MUTED,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": INK_MUTED,
        "ytick.color": INK_MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "lines.linewidth": 2,
        "legend.frameon": False,
    }
)


def write_results(name: str, markdown: str) -> None:
    """Replace the block between results markers in README.md."""
    text = README.read_text()
    pattern = re.compile(
        rf"(<!-- results:{name}:start -->\n).*?(<!-- results:{name}:end -->)", re.DOTALL
    )
    if not pattern.search(text):
        raise RuntimeError(f"README is missing the results:{name} markers")
    README.write_text(pattern.sub(lambda m: m.group(1) + markdown + "\n" + m.group(2), text))


def bs_convergence(n_seeds: int = 200) -> None:
    """RMSE of the MC price vs the analytical price, as a function of path count."""
    exact = float(bs_price(**BASE))
    ns = np.unique(np.logspace(2, 5.5, 15).astype(int) // 2 * 2)

    rmse = {}
    for anti in (False, True):
        rmse[anti] = np.array(
            [
                np.sqrt(
                    np.mean(
                        [
                            (
                                bs_mc_price(**BASE, n_paths=int(n), antithetic=anti, seed=s).price
                                - exact
                            )
                            ** 2
                            for s in range(n_seeds)
                        ]
                    )
                )
                for n in ns
            ]
        )

    fig, ax = plt.subplots(figsize=(7, 4.2))
    # Reference guide with slope -1/2, drawn below both series so it doesn't hide them.
    ref = 0.35 * rmse[True][0] * np.sqrt(ns[0] / ns)
    ax.plot(ns, ref, color=INK_MUTED, lw=1, ls="--", label=r"Reference: error $\propto 1/\sqrt{n}$")
    for anti, color, label in (
        (False, BLUE, "Plain Monte Carlo"),
        (True, ORANGE, "Antithetic variates"),
    ):
        ax.plot(ns, rmse[anti], color=color, marker="o", ms=4, label=label)
        ax.annotate(
            label,
            (ns[-1], rmse[anti][-1]),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            color=INK,
            fontsize=9,
        )
    ax.set(
        xscale="log",
        yscale="log",
        xlabel="Number of paths n",
        ylabel="Root-mean-square pricing error",
    )
    ax.set_title("Monte Carlo error under Black–Scholes falls like 1/√n", pad=12)
    ax.text(
        0,
        1.0,
        f"ATM call, S₀=K=100, T=1, r=5%, σ=20%; RMSE over {n_seeds} seeds",
        transform=ax.transAxes,
        color=INK_MUTED,
        fontsize=8.5,
        va="bottom",
    )
    ax.legend(loc="lower left")
    ax.set_xlim(right=ns[-1] * 4)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "bs_mc_convergence.png", dpi=160)
    plt.close(fig)


def bs_results_table(n_coverage: int = 1000) -> None:
    exact = float(bs_price(**BASE))
    rows = [
        "| Paths n | Plain SE | Antithetic SE | Variance reduction | "
        "Run time (plain) | 95% CI coverage |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for n in (1_000, 10_000, 100_000, 1_000_000):
        t0 = time.perf_counter()
        plain = bs_mc_price(**BASE, n_paths=n, seed=0)
        elapsed = time.perf_counter() - t0
        anti = bs_mc_price(**BASE, n_paths=n, antithetic=True, seed=0)
        covered = 0
        if n <= 10_000:
            for s in range(n_coverage):
                lo, hi = bs_mc_price(**BASE, n_paths=n, seed=10_000 + s).ci
                covered += lo <= exact <= hi
            coverage = f"{covered / n_coverage:.1%}"
        else:
            coverage = "–"
        rows.append(
            f"| {n:,} | {plain.std_error:.4f} | {anti.std_error:.4f} | "
            f"{(plain.std_error / anti.std_error) ** 2:.2f}× | "
            f"{elapsed * 1e3:.1f} ms | {coverage} |"
        )
    note = (
        f"\nAnalytical price: **{exact:.4f}**. Coverage is the share of {n_coverage} "
        "independent runs whose 95% confidence interval contains the analytical price "
        "(should be close to 95%). Run times are single-threaded and only indicative."
    )
    write_results("bs", "\n".join(rows) + "\n" + note)


def heston_cf(params: HestonParams = H_PARAMS):
    m = H_MKT
    return lambda u: heston_char_func(u, m["S0"], m["T"], m["r"], params, m["q"])


def heston_smile() -> None:
    """Implied-volatility smile of Heston prices for three spot–vol correlations."""
    m = H_MKT
    strikes = np.linspace(70, 140, 57)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    styles = ((-0.7, BLUE, "-"), (0.0, ORANGE, "-"), (0.7, INK_MUTED, ":"))
    for rho, color, ls in styles:
        p = HestonParams(H_PARAMS.v0, H_PARAMS.kappa, H_PARAMS.theta, H_PARAMS.xi, rho)
        prices = carr_madan_fft(heston_cf(p), m["S0"], strikes, m["T"], m["r"], m["q"])
        ivs = [
            implied_vol(float(c), m["S0"], k, m["T"], m["r"], m["q"])
            for c, k in zip(prices, strikes, strict=True)
        ]
        ax.plot(strikes, ivs, color=color, ls=ls, label=f"Heston, ρ = {rho:+.1f}")
    ax.axhline(
        np.sqrt(H_PARAMS.theta), color=INK, lw=1, ls="--", label="Black–Scholes, σ = √θ = 20%"
    )
    ax.axvline(m["S0"], color=GRID, lw=1)
    ax.set(xlabel="Strike K", ylabel="Black–Scholes implied volatility")
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_title("Heston produces a skew; Black–Scholes is flat", pad=12)
    ax.text(
        0,
        1.0,
        "T = 1, v₀ = θ = 0.04, κ = 1.5, ξ = 0.5; prices by Carr–Madan FFT",
        transform=ax.transAxes,
        color=INK_MUTED,
        fontsize=8.5,
        va="bottom",
    )
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "heston_smile.png", dpi=160)
    plt.close(fig)


def heston_fourier_table() -> None:
    """FFT accuracy and speed against direct numerical integration."""
    m = H_MKT
    cf = heston_cf()
    strikes = np.linspace(80, 120, 9)
    t0 = time.perf_counter()
    ref = fourier_price_quad(cf, m["S0"], strikes, m["T"], m["r"], m["q"])
    t_quad = time.perf_counter() - t0

    rows = [
        "| FFT points N | Grid spacing η | Max abs error vs integration | Run time (FFT) |",
        "|---:|---:|---:|---:|",
    ]
    for N, eta in ((256, 0.25), (1024, 0.25), (4096, 0.25), (4096, 0.10)):
        t0 = time.perf_counter()
        fft = carr_madan_fft(cf, m["S0"], strikes, m["T"], m["r"], m["q"], N=N, eta=eta)
        elapsed = time.perf_counter() - t0
        rows.append(f"| {N:,} | {eta} | {np.max(np.abs(fft - ref)):.1e} | {elapsed * 1e3:.1f} ms |")
    note = (
        f"\nStrikes 80–120 (9 strikes), damping α = 1.5. Direct integration of the same "
        f"strikes took {t_quad * 1e3:.0f} ms. One FFT prices the whole strike grid at once."
    )
    write_results("heston_fft", "\n".join(rows) + "\n" + note)


def heston_mc_table(n_paths: int = 400_000, n_runs: int = 10) -> None:
    """Heston MC vs Fourier: time-discretisation bias, separated from statistical noise.

    Each row averages ``n_runs`` independent runs, so the standard error of the mean is
    small enough for the bias of the Euler scheme to be visible.
    """
    m = H_MKT
    K = 100.0
    ref = float(fourier_price_quad(heston_cf(), m["S0"], K, m["T"], m["r"], m["q"])[0])
    rows = [
        "| Time steps | Mean MC price | Std. error of mean | Bias (MC − Fourier) | "
        "Bias in SEs | Run time per run |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for n_steps in (10, 25, 50, 100, 200):
        prices = []
        t0 = time.perf_counter()
        for seed in range(n_runs):
            res = heston_mc_price(
                m["S0"],
                K,
                m["T"],
                m["r"],
                H_PARAMS,
                m["q"],
                n_paths=n_paths,
                n_steps=n_steps,
                antithetic=True,
                seed=1000 * n_steps + seed,
            )
            prices.append(res.price)
        elapsed = (time.perf_counter() - t0) / n_runs
        mean = float(np.mean(prices))
        se = float(np.std(prices, ddof=1) / np.sqrt(n_runs))
        bias = mean - ref
        rows.append(
            f"| {n_steps} | {mean:.4f} | {se:.4f} | {bias:+.4f} | "
            f"{abs(bias) / se:.1f} | {elapsed:.2f} s |"
        )
    note = (
        f"\nATM call, Fourier reference price **{ref:.4f}**. Each row averages {n_runs} "
        f"independent runs of {n_paths:,} antithetic paths (full-truncation Euler). The bias "
        "shrinks as the time step falls; with few steps it is many times the statistical "
        "error, which a single run's confidence interval would not reveal."
    )
    write_results("heston_mc", "\n".join(rows) + "\n" + note)


def greeks_figure() -> None:
    """Delta and gamma across spot: Black–Scholes at sigma = sqrt(theta) vs Heston."""
    m = H_MKT
    K = 100.0
    spots = np.linspace(70, 130, 61)
    bs_delta, bs_gamma, h_delta, h_gamma = [], [], [], []
    for spot in spots:
        g = bs_greeks(spot, K, m["T"], m["r"], float(np.sqrt(H_PARAMS.theta)), m["q"])
        h = heston_greeks(float(spot), K, m["T"], m["r"], H_PARAMS, m["q"])
        bs_delta.append(float(g.delta))
        bs_gamma.append(float(g.gamma))
        h_delta.append(float(h.delta))
        h_gamma.append(float(h.gamma))

    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, bs_vals, h_vals, name in (
        (left, bs_delta, h_delta, "Delta"),
        (right, bs_gamma, h_gamma, "Gamma"),
    ):
        ax.plot(spots, bs_vals, color=INK_MUTED, ls="--", label="Black–Scholes, σ = √θ = 20%")
        ax.plot(spots, h_vals, color=BLUE, label="Heston (FFT, finite differences)")
        ax.axvline(K, color=GRID, lw=1)
        ax.set(xlabel="Spot S₀", ylabel=name)
        ax.set_title(f"{name} of a call, K = 100, T = 1", loc="left")
        ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "greeks.png", dpi=160)
    plt.close(fig)


def greeks_table() -> None:
    """ATM call Greeks under both models, with the pathwise Monte Carlo delta."""
    m = H_MKT
    K = 100.0
    bs = bs_greeks(m["S0"], K, m["T"], m["r"], float(np.sqrt(H_PARAMS.theta)), m["q"])
    h = heston_greeks(m["S0"], K, m["T"], m["r"], H_PARAMS, m["q"])
    S_T = simulate_heston_terminal(
        m["S0"],
        m["T"],
        m["r"],
        H_PARAMS,
        m["q"],
        n_paths=400_000,
        n_steps=200,
        antithetic=True,
        seed=0,
    )
    mc = pathwise_delta(S_T, m["S0"], K, m["T"], m["r"], antithetic=True)
    rows = [
        "| Greek | Black–Scholes (σ = 20%) | Heston (FFT, finite differences) | "
        "Heston (pathwise Monte Carlo) |",
        "|---|---:|---:|---:|",
        f"| Delta | {float(bs.delta):.4f} | {float(h.delta):.4f} | "
        f"{mc.price:.4f} ± {mc.std_error:.4f} |",
        f"| Gamma | {float(bs.gamma):.4f} | {float(h.gamma):.4f} | n/a |",
        f"| Vega (per 1.00 of vol) | {float(bs.vega):.2f} | {float(h.vega):.2f} | n/a |",
    ]
    note = (
        "\nATM call, same base case as above. The Heston delta is higher: with ρ < 0 the "
        "implied volatility at a fixed strike rises with the spot (the skew moves with "
        "moneyness), which adds a vega effect to the pure spot sensitivity. "
        "Heston vega is the sensitivity to the initial "
        "volatility √v₀; because variance reverts towards θ, it is smaller than the "
        "Black–Scholes vega. The Monte Carlo delta (400,000 antithetic paths, 200 time steps) "
        "is shown ± one standard error."
    )
    write_results("greeks", "\n".join(rows) + "\n" + note)


if __name__ == "__main__":
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    bs_convergence()
    bs_results_table()
    heston_smile()
    heston_fourier_table()
    heston_mc_table()
    greeks_figure()
    greeks_table()
    print(f"Figures written to {FIG_DIR.relative_to(ROOT)}; README results updated.")
