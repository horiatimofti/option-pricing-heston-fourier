# Option Pricing: Black–Scholes and Heston Models

[![CI](https://github.com/horiatimofti/option-pricing-heston-fourier/actions/workflows/ci.yml/badge.svg)](https://github.com/horiatimofti/option-pricing-heston-fourier/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://heston-black-scholes-option-pricing.streamlit.app)

Pricing European options under constant volatility (Black–Scholes) and stochastic volatility
(Heston), and comparing two numerical methods — **Monte Carlo simulation** and **Fourier
inversion (Carr–Madan FFT)** — on accuracy, uncertainty and cost.

**[Try the interactive demo](https://heston-black-scholes-option-pricing.streamlit.app)**: prices, Greeks, the Heston implied-volatility smile and
Monte Carlo convergence, with every model parameter adjustable in the browser.

The central question is not just *what is the price?* but **how accurate is each method, and
where does it break down?** Two comparisons are kept strictly separate:

- **Model comparison:** Black–Scholes vs Heston: what changes when volatility is random.
- **Method comparison:** Monte Carlo vs Fourier, run on the **same** Heston model and parameters,
  so any difference is numerical error, not a modelling difference.

![Monte Carlo convergence under Black–Scholes](reports/figures/bs_mc_convergence.png)

## Walkthrough notebooks

The notebooks explain the mathematics step by step, run the tested code from `src/` and show the
results.

| # | Notebook | Covers |
|---|---|---|
| 01 | [Black–Scholes: closed form and Monte Carlo](notebooks/01_black_scholes_and_monte_carlo.ipynb) | Risk-neutral valuation, Itô's lemma, the pricing formula, Monte Carlo error, antithetic variates, confidence-interval coverage, implied volatility |
| 02 | [Heston: stochastic volatility and Fourier pricing](notebooks/02_heston_and_fourier_pricing.ipynb) | The Heston model and Feller condition, the characteristic function and the "little Heston trap", Carr–Madan FFT, checks against Gil-Pelaez integration, Monte Carlo discretisation bias, the implied-volatility smile |
| 03 | [Greeks: sensitivities and hedging](notebooks/03_greeks_and_hedging.ipynb) | Black–Scholes Greeks and how they vary with spot and maturity, discrete delta hedging, Heston Greeks by finite differences and the choice of bump, the pathwise Monte Carlo delta, Black–Scholes vs Heston Greeks |

## What is implemented

| Component | Validation |
|---|---|
| Black–Scholes closed-form prices (calls, puts) and implied volatility | Textbook value, put–call parity |
| Black–Scholes Monte Carlo with standard errors, confidence intervals and antithetic variates | Agreement with the closed form, 1/√n error scaling, CI coverage |
| Heston characteristic function ("little Heston trap" form) | φ(0) = 1, martingale condition, long-maturity continuity |
| Heston pricing by Carr–Madan FFT | Direct (Gil-Pelaez) integration, Black–Scholes limit, put–call parity |
| Heston Monte Carlo (full-truncation Euler) | Agreement with the Fourier price within its confidence interval |
| Greeks: closed form (Black–Scholes), finite differences of the FFT price (Heston), pathwise Monte Carlo delta | Finite differences, call–put relations, Black–Scholes limit, Monte Carlo within its confidence interval |
| Interactive Streamlit demo | Prices, Greeks, implied-volatility smile, Monte Carlo uncertainty and convergence |

## Key results

All numbers below are produced by [`scripts/make_figures.py`](scripts/make_figures.py); none are
typed by hand.

### Black–Scholes: Monte Carlo vs closed form (ATM call, S₀ = K = 100, T = 1, r = 5%, σ = 20%)

<!-- results:bs:start -->
| Paths n | Plain SE | Antithetic SE | Variance reduction | Run time (plain) | 95% CI coverage |
|---:|---:|---:|---:|---:|---:|
| 1,000 | 0.4389 | 0.3447 | 1.62× | 0.2 ms | 95.3% |
| 10,000 | 0.1462 | 0.1017 | 2.06× | 0.2 ms | 94.5% |
| 100,000 | 0.0465 | 0.0329 | 1.99× | 2.0 ms | – |
| 1,000,000 | 0.0147 | 0.0104 | 2.00× | 34.1 ms | – |

Analytical price: **10.4506**. Coverage is the share of 1000 independent runs whose 95% confidence interval contains the analytical price (should be close to 95%). Run times are single-threaded and only indicative.
<!-- results:bs:end -->

### Heston: the implied-volatility smile

![Heston implied-volatility smile](reports/figures/heston_smile.png)

Negative spot–vol correlation makes falling prices coincide with rising volatility, which fattens
the left tail and produces the downward skew seen in equity options. Black–Scholes, with one
constant volatility, cannot produce any smile.

### Heston: Carr–Madan FFT vs direct integration

<!-- results:heston_fft:start -->
| FFT points N | Grid spacing η | Max abs error vs integration | Run time (FFT) |
|---:|---:|---:|---:|
| 256 | 0.25 | 2.0e-02 | 0.7 ms |
| 1,024 | 0.25 | 3.4e-05 | 0.5 ms |
| 4,096 | 0.25 | 2.4e-07 | 1.1 ms |
| 4,096 | 0.1 | 1.1e-06 | 2.2 ms |

Strikes 80–120 (9 strikes), damping α = 1.5. Direct integration of the same strikes took 17 ms. One FFT prices the whole strike grid at once.
<!-- results:heston_fft:end -->

### Heston: Monte Carlo vs Fourier (same model, same parameters)

<!-- results:heston_mc:start -->
| Time steps | Mean MC price | Std. error of mean | Bias (MC − Fourier) | Bias in SEs | Run time per run |
|---:|---:|---:|---:|---:|---:|
| 10 | 10.1861 | 0.0034 | +0.1306 | 38.2 | 0.12 s |
| 25 | 10.0866 | 0.0055 | +0.0311 | 5.7 | 0.29 s |
| 50 | 10.0724 | 0.0030 | +0.0170 | 5.6 | 0.53 s |
| 100 | 10.0683 | 0.0048 | +0.0128 | 2.7 | 1.13 s |
| 200 | 10.0586 | 0.0037 | +0.0031 | 0.8 | 1.89 s |

ATM call, Fourier reference price **10.0555**. Each row averages 10 independent runs of 400,000 antithetic paths (full-truncation Euler). The bias shrinks as the time step falls; with few steps it is many times the statistical error, which a single run's confidence interval would not reveal.
<!-- results:heston_mc:end -->

### Greeks

![Delta and gamma under Black–Scholes and Heston](reports/figures/greeks.png)

<!-- results:greeks:start -->
| Greek | Black–Scholes (σ = 20%) | Heston (FFT, finite differences) | Heston (pathwise Monte Carlo) |
|---|---:|---:|---:|
| Delta | 0.6368 | 0.7382 | 0.7384 ± 0.0006 |
| Gamma | 0.0188 | 0.0168 | n/a |
| Vega (per 1.00 of vol) | 37.52 | 18.20 | n/a |

ATM call, same base case as above. The Heston delta is higher: with ρ < 0 the implied volatility at a fixed strike rises with the spot (the skew moves with moneyness), which adds a vega effect to the pure spot sensitivity. Heston vega is the sensitivity to the initial volatility √v₀; because variance reverts towards θ, it is smaller than the Black–Scholes vega. The Monte Carlo delta (400,000 antithetic paths, 200 time steps) is shown ± one standard error.
<!-- results:greeks:end -->

## Methods

A summary; the derivations are worked through step by step in the
[walkthrough notebooks](#walkthrough-notebooks).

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

Its characteristic function $\varphi(u) = \mathbb{E}^{\mathbb{Q}}[e^{iu\ln S_T}]$ is known in
closed form. It is coded in the "little Heston trap" form (Albrecher et al., 2007), which avoids the
branch-cut discontinuity of Heston's original formula at long maturities.

**Carr–Madan FFT.** The call price as a function of log-strike $k$ is damped by $e^{\alpha k}$ so
that its Fourier transform exists:

$$\psi(v) = \frac{e^{-rT}\,\varphi\big(v - (\alpha+1)i\big)}{\alpha^2 + \alpha - v^2 + i(2\alpha+1)v},
\qquad C(k) = \frac{e^{-\alpha k}}{\pi}\int_0^\infty \mathrm{Re}\big[e^{-ivk}\psi(v)\big]\,dv.$$

Discretising the integral with Simpson weights turns it into one FFT that prices $N$ log-strikes
at once; prices at arbitrary strikes come from cubic interpolation on that grid. As an independent
check, the same prices are computed by Gil-Pelaez inversion with adaptive quadrature, which uses
no damping and no FFT grid.

**Heston Monte Carlo.** $S_T$ cannot be sampled exactly, so the variance path is simulated with a
full-truncation Euler scheme (Lord et al., 2010): $v_t$ may become negative, but
$v_t^+ = \max(v_t, 0)$ is used in the drift and diffusion. The estimator therefore has two errors:
statistical error, reported by the standard error, and time-discretisation bias, which the
standard error does not capture and which is measured against the Fourier price.

**Greeks.** Black–Scholes delta, gamma, vega, theta and rho are computed in closed form. Heston
has no closed-form Greeks, so delta and gamma come from central finite differences of the FFT
price in $S_0$, and vega from a central difference in the initial volatility $\sqrt{v_0}$; the
Fourier price is accurate to about $10^{-7}$, so the differences are accurate to several digits.
Monte Carlo delta uses the pathwise method: given the simulated path, $S_T$ is proportional to
$S_0$, so $\partial S_T/\partial S_0 = S_T/S_0$ and

$$\Delta_{\text{call}} = e^{-rT}\,\mathbb{E}\!\left[\mathbf{1}_{\{S_T > K\}}\,\frac{S_T}{S_0}\right],$$

estimated from the same paths as the price and reported with its standard error. Gamma has no
pathwise estimator, because the derivative of the payoff is a step function. Notebook 03 works through all three methods and a discrete delta-hedging experiment.

## Validation

How correctness is checked ([`tests/`](tests/), run automatically on every push):

- Black–Scholes reproduces the standard textbook value (Hull: 10.4506 for the base case).
- Put–call parity holds to machine precision across strikes, with and without dividends.
- Monte Carlo prices lie within 4 standard errors of the closed form, for calls and puts, with and
  without antithetic variates.
- The Monte Carlo standard error scales as $1/\sqrt{n}$.
- Implied volatility recovers the input volatility to $10^{-8}$.
- The Heston characteristic function satisfies $\varphi(0) = 1$, the martingale condition
  $\varphi(-i) = S_0e^{(r-q)T}$ and $\varphi(-u) = \overline{\varphi(u)}$, and stays continuous at
  long maturities.
- Heston reduces to Black–Scholes with $\sigma = \sqrt{\theta}$ as vol-of-vol $\xi \to 0$
  (with $v_0 = \theta$).
- The Carr–Madan FFT agrees with the direct-integration price to within $10^{-4}$.
- Heston prices satisfy put–call parity and the no-arbitrage bounds, and negative correlation
  gives a downward implied-volatility skew.
- Black–Scholes Greeks match finite differences of the closed-form price, and satisfy the
  call–put relations (e.g. $\Delta_{\text{call}} - \Delta_{\text{put}} = e^{-qT}$).
- Heston Greeks reduce to the Black–Scholes Greeks as $\xi \to 0$; the Heston vega then equals
  the Black–Scholes vega scaled by $(1 - e^{-\kappa T})/(\kappa T)$, because only the initial
  variance is bumped and it decays towards $\theta$.
- The pathwise Monte Carlo delta agrees with the finite-difference delta within its confidence
  interval, under both models.
- Heston Monte Carlo matches the forward $S_0e^{(r-q)T}$ and agrees with the Fourier price within
  4 standard errors plus a small allowance for time-discretisation bias.

## Quick start

Requires [uv](https://docs.astral.sh/uv/), which installs a suitable Python automatically.

```bash
uv sync                                  # create the environment
uv run pytest                            # run the tests
uv run python scripts/make_figures.py    # regenerate all figures and README results
uv run streamlit run app.py              # launch the interactive demo
```

The demo is also hosted on Streamlit Community Cloud: [heston-black-scholes-option-pricing.streamlit.app](https://heston-black-scholes-option-pricing.streamlit.app).

## Repository layout

```
src/option_pricing/
  black_scholes.py     closed-form prices and vega
  monte_carlo.py       MC estimator, standard error, confidence interval, antithetic variates
  implied_vol.py       Black–Scholes implied volatility (Brent root-finding)
  heston.py            Heston parameters and characteristic function
  fourier.py           Carr–Madan FFT and direct-integration (Gil-Pelaez) pricing
  heston_mc.py         Heston Monte Carlo, full-truncation Euler
  greeks.py            Greeks: closed form, finite differences, pathwise Monte Carlo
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
- The FFT prices off-grid strikes by cubic interpolation, and its accuracy depends on the choice
  of damping $\alpha$, grid size $N$ and spacing $\eta$ (see the table above).
- Heston Monte Carlo uses a first-order Euler scheme; exact or higher-order schemes (e.g.
  Andersen's QE scheme) would reduce the time-discretisation bias.

## References

- Black, F. & Scholes, M. (1973). The pricing of options and corporate liabilities.
  *Journal of Political Economy*, 81(3).
- Heston, S. (1993). A closed-form solution for options with stochastic volatility with
  applications to bond and currency options. *Review of Financial Studies*, 6(2).
- Carr, P. & Madan, D. (1999). Option valuation using the fast Fourier transform.
  *Journal of Computational Finance*, 2(4).
- Albrecher, H., Mayer, P., Schoutens, W. & Tistaert, J. (2007). The little Heston trap.
  *Wilmott Magazine*.
- Lord, R., Koekkoek, R. & van Dijk, D. (2010). A comparison of biased simulation schemes for
  stochastic volatility models. *Quantitative Finance*, 10(2).
- Glasserman, P. (2003). *Monte Carlo Methods in Financial Engineering*. Springer.

## License

MIT — see [LICENSE](LICENSE).
