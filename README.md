# 📈 GBM & Heston Stock Price Simulator

> Monte Carlo simulation · Black-Scholes pricing · Stochastic volatility · Interactive Streamlit UI

A quantitative finance project demonstrating stochastic processes, parameter estimation from real market data, Monte Carlo risk analytics, and options pricing — built as a clean Python package.

---

## Demo

| Price Path Fan Chart | Option Payoff + Greeks |
|---|---|
| ![Price Paths](output/price_paths.png) | ![Option Payoff](output/option_payoff_call.png) |

---

## Features

**GBM Simulator** — Exact log-normal discretization (no Euler-Maruyama bias), vectorized NumPy

**Heston Stochastic Volatility** — Mean-reverting CIR variance, correlated Brownian motions, captures vol smile

**Parameter Estimation** — Live market data via yfinance, log-return MLE with Itô correction

**Monte Carlo Analytics** — VaR 95%/99%, CVaR/Expected Shortfall, percentile bands

**Black-Scholes Pricer** — European calls/puts, full Greeks (Δ Γ ν Θ ρ), implied vol solver

**Streamlit Web UI** — Live sliders, GBM/Heston toggle, real ticker data fetch, chart downloads

---

## Quickstart

```bash
pip install -r requirements.txt

# CLI — manual parameters
python3 main.py --no-fetch --mu 0.12 --sigma 0.22 --S0 185.50

# CLI — live market data
python3 main.py --ticker AAPL --period 2y --n-paths 5000

# Streamlit UI
streamlit run app.py
```

---

## Project Structure

```
gbm_simulator/
├── src/
│   ├── gbm.py             # GBM exact discretization
│   ├── heston.py          # Heston stochastic vol model
│   ├── estimator.py       # Parameter estimation (yfinance)
│   ├── black_scholes.py   # BS pricer + Greeks + implied vol
│   ├── analytics.py       # VaR, CVaR, summary stats
│   └── visualizer.py      # Matplotlib figures
├── app.py                 # Streamlit web UI
├── main.py                # CLI entry point
└── requirements.txt
```

---

## Math

### GBM Exact Discretization

$$S(t+\Delta t) = S(t)\exp\left[\left(\mu - \frac{\sigma^2}{2}\right)\Delta t + \sigma\sqrt{\Delta t}\,Z\right], \quad Z\sim\mathcal{N}(0,1)$$

### Heston Stochastic Variance

$$dS = \mu S\,dt + \sqrt{V}\,S\,dW_S \qquad dV = \kappa(\theta - V)\,dt + \xi\sqrt{V}\,dW_V$$

Feller condition: $2\kappa\theta > \xi^2$

### Parameter Estimation (Itô correction)

$$\hat{\mu} = \bar{r}\cdot 252 + \frac{\hat{\sigma}^2}{2}$$

### Black-Scholes

$$C = S\,\mathcal{N}(d_1) - Ke^{-rT}\mathcal{N}(d_2), \quad d_1 = \frac{\ln(S/K)+(r+\sigma^2/2)T}{\sigma\sqrt{T}}$$

---

## Key Design Decisions

| Decision | Rationale |
|---|---|
| Exact GBM discretization | Preserves log-normality at every step; Euler introduces drift bias |
| Itô drift correction | Log-return MLE estimates μ−σ²/2, not μ |
| CVaR alongside VaR | VaR is not sub-additive; CVaR is a coherent risk measure |
| Full truncation (Heston) | Prevents negative variance without reflection bias |
| Vectorized NumPy | All N×T normals drawn in one call — no Python loops |

---

`Python 3.11` · `NumPy` · `SciPy` · `Matplotlib` · `pandas` · `yfinance` · `Streamlit`