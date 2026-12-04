# Option Pricing: Black–Scholes and Heston Models

[![CI](https://github.com/horiatimofti/option-pricing-heston-fourier/actions/workflows/ci.yml/badge.svg)](https://github.com/horiatimofti/option-pricing-heston-fourier/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Pricing European options under constant volatility (Black–Scholes) and stochastic volatility
(Heston), and comparing two numerical methods — **Monte Carlo simulation** and **Fourier
inversion (Carr–Madan FFT)** — on accuracy, uncertainty and cost.

The central question is not just *what is the price?* but **how accurate is each method, and
where does it break down?** Two comparisons are kept strictly separate:

- **Model comparison:** Black–Scholes vs Heston: what changes when volatility is random.
- **Method comparison:** Monte Carlo vs Fourier, run on the **same** Heston model and parameters,
  so any difference is numerical error, not a modelling difference.

![Monte Carlo convergence under Black–Scholes](reports/figures/bs_mc_convergence.png)

## Walkthrough notebooks

The project is presented as a series of notebooks that explain the mathematics, run the tested
code from `src/`, and show the results. Start here:

| # | Notebook | Covers |
|---|---|---|
| 01 | [Black–Scholes: closed form and Monte Carlo](notebooks/01_black_scholes_and_monte_carlo.ipynb) | Risk-neutral valuation, Itô's lemma, the pricing formula, Monte Carlo error, antithetic variates, confidence-interval coverage, implied volatility |

## Status

| Step | Component | Status |
|---|---|---|
| 1 | Black–Scholes analytical price (calls, puts) | ✅ Done, tested |
| 2 | Black–Scholes Monte Carlo: standard error, confidence intervals, antithetic variates | ✅ Done, tested |
| 3 | Heston pricing via Carr–Madan FFT | In progress |
| 4 | Heston Monte Carlo, compared with FFT | In progress |
| 5 | Interactive demo (prices, implied-vol smile, MC uncertainty, convergence) | Black–Scholes part done |

## Key results

All numbers below are produced by [`scripts/make_figures.py`](scripts/make_figures.py); none are
typed by hand.

### Black–Scholes: Monte Carlo vs closed form (ATM call, S₀ = K = 100, T = 1, r = 5%, σ = 20%)

<!-- results:bs:start -->
| Paths n | Plain SE | Antithetic SE | Variance reduction | Run time (plain) | 95% CI coverage |
|---:|---:|---:|---:|---:|---:|
| 1,000 | 0.4389 | 0.3447 | 1.62× | 0.1 ms | 95.3% |
| 10,000 | 0.1462 | 0.1017 | 2.06× | 0.1 ms | 94.5% |
| 100,000 | 0.0465 | 0.0329 | 1.99× | 1.1 ms | – |
| 1,000,000 | 0.0147 | 0.0104 | 2.00× | 13.0 ms | – |

Analytical price: **10.4506**. Coverage is the share of 1000 independent runs whose 95% confidence interval contains the analytical price (should be close to 95%). Run times are single-threaded and only indicative.
<!-- results:bs:end -->

### Heston: Fourier vs Monte Carlo

*In progress.*

## Methods

A summary; full derivations are in the [walkthrough notebooks](#walkthrough-notebooks).

**Risk-neutral valuation.** A European option is worth its discounted expected payoff under the
risk-neutral measure $\mathbb{Q}$:

$$V_0 = e^{-rT}\,\mathbb{E}^{\mathbb{Q}}\big[\text{payoff}(S_T)\big].$$

**Black–Scholes.** With $dS_t = (r-q)S_t\,dt + \sigma S_t\,dW_t$, the call price is

$$C = S_0e^{-qT}N(d_1) - Ke^{-rT}N(d_2), \qquad
d_{1,2} = \frac{\ln(S_0/K) + (r - q \pm \tfrac12\sigma^2)T}{\sigma\sqrt{T}},$$

and puts follow from put–call parity $C - P = S_0e^{-qT} - Ke^{-rT}$.

**Monte Carlo.** $S_T$ is sampled exactly, so the only error is statistical. The estimator
$\hat V = \frac1n\sum_i e^{-rT}\,\text{payoff}(S_T^{(i)})$ has standard error $s/\sqrt{n}$,
which gives a CLT-based confidence interval. Antithetic variates pair each draw $Z$ with $-Z$;
the standard error is computed on pair averages, because the two paths in a pair are not
independent.

**Heston.** Variance follows a mean-reverting square-root process

$$dS_t = (r-q)S_t\,dt + \sqrt{v_t}\,S_t\,dW^S_t, \qquad
dv_t = \kappa(\theta - v_t)\,dt + \xi\sqrt{v_t}\,dW^v_t, \qquad
d\langle W^S, W^v\rangle_t = \rho\,dt.$$

Its characteristic function is known in closed form, which allows Fourier (Carr–Madan FFT)
pricing across a whole strike grid at once. Monte Carlo requires time discretisation and therefore
introduces a bias in addition to statistical error.

## Validation

How correctness is checked ([`tests/`](tests/), run automatically on every push):

- Black–Scholes reproduces the standard textbook value (Hull: 10.4506 for the base case).
- Put–call parity holds to machine precision across strikes, with and without dividends.
- Monte Carlo prices lie within 4 standard errors of the closed form, for calls and puts, with and
  without antithetic variates.
- The Monte Carlo standard error scales as $1/\sqrt{n}$.
- Implied volatility recovers the input volatility to $10^{-8}$.
- *In progress:* Heston FFT reduces to Black–Scholes as vol-of-vol $\xi \to 0$; FFT agrees with an
  independent numerical-integration price; Heston Monte Carlo agrees with FFT within its
  confidence interval.

## Quick start

Requires [uv](https://docs.astral.sh/uv/), which installs a suitable Python automatically.

```bash
uv sync                                  # create the environment
uv run pytest                            # run the tests
uv run python scripts/make_figures.py    # regenerate all figures and README results
uv run streamlit run app.py              # launch the interactive demo
```

## Repository layout

```
src/option_pricing/
  black_scholes.py     closed-form prices and vega
  monte_carlo.py       MC estimator, standard error, confidence interval, antithetic variates
  implied_vol.py       Black–Scholes implied volatility (Brent root-finding)
  heston.py            Heston model (in progress)
tests/                 correctness tests
scripts/               make_figures.py: reproduces every figure and table in this README
notebooks/             walkthrough notebooks: mathematics, code and results
reports/figures/       generated figures
app.py                 Streamlit demo
```

## Limitations

- European payoffs only; no early exercise.
- Constant interest rate and dividend yield.
- Confidence intervals rely on the normal approximation (CLT), which is reliable only for
  sufficiently large path counts.
- Model parameters are illustrative; the models are not yet calibrated to market prices.

## References

- Black, F. & Scholes, M. (1973). The pricing of options and corporate liabilities.
  *Journal of Political Economy*, 81(3).
- Heston, S. (1993). A closed-form solution for options with stochastic volatility with
  applications to bond and currency options. *Review of Financial Studies*, 6(2).
- Carr, P. & Madan, D. (1999). Option valuation using the fast Fourier transform.
  *Journal of Computational Finance*, 2(4).
- Albrecher, H., Mayer, P., Schoutens, W. & Tistaert, J. (2007). The little Heston trap.
  *Wilmott Magazine*.
- Glasserman, P. (2003). *Monte Carlo Methods in Financial Engineering*. Springer.

## License

MIT — see [LICENSE](LICENSE).
