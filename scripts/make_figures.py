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

from option_pricing import bs_mc_price, bs_price
from option_pricing.black_scholes import OptionType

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


if __name__ == "__main__":
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    bs_convergence()
    bs_results_table()
    print(f"Figures written to {FIG_DIR.relative_to(ROOT)}; README results updated.")
