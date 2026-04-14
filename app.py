"""
Streamlit web UI for the GBM + Heston Stock Price Simulator.

Run with:
    streamlit run app.py
"""

import io
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent))

from src.gbm import GBMConfig, simulate_gbm, final_prices, path_statistics
from src.heston import HestonConfig, simulate_heston, heston_path_statistics
from src.black_scholes import OptionSpec, price_option, price_over_spot
from src.analytics import summarize_simulation
from src.estimator import estimate_parameters

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="GBM & Heston Simulator",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Global style ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@300;400;500;600&family=IBM+Plex+Sans:wght@300;400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'IBM Plex Sans', sans-serif;
}
code, pre, .stCode {
    font-family: 'IBM Plex Mono', monospace !important;
}

/* Dark background */
.stApp { background-color: #0d1117; }
section[data-testid="stSidebar"] { background-color: #0d1117; border-right: 1px solid #21262d; }

/* Metric cards */
[data-testid="metric-container"] {
    background: #161b22;
    border: 1px solid #21262d;
    border-radius: 8px;
    padding: 12px 16px;
}
[data-testid="stMetricValue"] { color: #58a6ff; font-family: 'IBM Plex Mono', monospace; font-size: 1.4rem; }
[data-testid="stMetricLabel"] { color: #8b949e; font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.05em; }
[data-testid="stMetricDelta"] { font-family: 'IBM Plex Mono', monospace; }

/* Tab styling */
.stTabs [data-baseweb="tab-list"] { background: #161b22; border-radius: 8px; padding: 4px; gap: 4px; }
.stTabs [data-baseweb="tab"] { background: transparent; color: #8b949e; border-radius: 6px; font-family: 'IBM Plex Mono', monospace; font-size: 0.8rem; }
.stTabs [aria-selected="true"] { background: #21262d !important; color: #58a6ff !important; }

/* Sidebar labels */
.stSlider label, .stSelectbox label, .stTextInput label, .stNumberInput label {
    color: #8b949e !important;
    font-size: 0.75rem !important;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    font-family: 'IBM Plex Mono', monospace !important;
}

/* Header */
h1 { font-family: 'IBM Plex Mono', monospace !important; color: #e6edf3 !important; font-weight: 600 !important; }
h2, h3 { font-family: 'IBM Plex Mono', monospace !important; color: #c9d1d9 !important; }

/* Divider */
hr { border-color: #21262d; }

/* Info/warning boxes */
.stAlert { background: #161b22; border-color: #21262d; color: #8b949e; }

/* Buttons */
.stButton button {
    background: #21262d;
    color: #58a6ff;
    border: 1px solid #30363d;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.8rem;
    border-radius: 6px;
    transition: all 0.15s;
}
.stButton button:hover { background: #30363d; border-color: #58a6ff; }
</style>
""", unsafe_allow_html=True)

# ── Plot style constants ────────────────────────────────────────────────────────
STYLE = {
    "bg": "#0d1117", "surface": "#161b22", "grid": "#21262d",
    "text": "#e6edf3", "muted": "#8b949e",
    "blue": "#58a6ff", "green": "#3fb950", "red": "#f78166",
    "yellow": "#d29922", "purple": "#bc8cff",
}

def _fig(w=11, h=5):
    fig, ax = plt.subplots(figsize=(w, h))
    fig.patch.set_facecolor(STYLE["bg"])
    ax.set_facecolor(STYLE["surface"])
    ax.tick_params(colors=STYLE["muted"], labelsize=8)
    ax.xaxis.label.set_color(STYLE["text"])
    ax.yaxis.label.set_color(STYLE["text"])
    ax.title.set_color(STYLE["text"])
    for spine in ax.spines.values():
        spine.set_color(STYLE["grid"])
    ax.grid(True, color=STYLE["grid"], lw=0.5, ls="--", alpha=0.7)
    return fig, ax

def _fig2(w=13, h=5):
    fig, axes = plt.subplots(1, 2, figsize=(w, h))
    fig.patch.set_facecolor(STYLE["bg"])
    for ax in axes:
        ax.set_facecolor(STYLE["surface"])
        ax.tick_params(colors=STYLE["muted"], labelsize=8)
        ax.xaxis.label.set_color(STYLE["text"])
        ax.yaxis.label.set_color(STYLE["text"])
        ax.title.set_color(STYLE["text"])
        for spine in ax.spines.values():
            spine.set_color(STYLE["grid"])
        ax.grid(True, color=STYLE["grid"], lw=0.5, ls="--", alpha=0.7)
    return fig, axes

def _to_bytes(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    buf.seek(0)
    return buf

# ══════════════════════════════════════════════════════════════════════════════
# HEADER
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div style="padding: 1.5rem 0 0.5rem 0;">
  <h1 style="margin:0; font-size:1.8rem; letter-spacing:-0.02em;">
    📈 GBM &amp; Heston Simulator
  </h1>
  <p style="color:#8b949e; font-family:'IBM Plex Mono',monospace; font-size:0.8rem; margin-top:4px;">
    Monte Carlo · Black-Scholes · Stochastic Volatility
  </p>
</div>
<hr style="margin: 0.5rem 0 1.5rem 0;"/>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("### ⚙️ Parameters")

    model_tab = st.selectbox("Model", ["GBM (Geometric Brownian Motion)", "Heston (Stochastic Vol)"])
    use_heston = "Heston" in model_tab

    st.markdown("---")
    st.markdown("**Market Data**")
    use_live = st.toggle("Fetch live data (yfinance)", value=False)

    ticker = ""
    live_params = None
    if use_live:
        ticker = st.text_input("Ticker", value="AAPL").upper()
        period = st.selectbox("History period", ["1y", "2y", "5y"], index=1)
        if st.button("📡 Fetch"):
            with st.spinner(f"Fetching {ticker}..."):
                try:
                    params, _ = estimate_parameters(ticker, period)
                    st.session_state["live_mu"] = params.mu
                    st.session_state["live_sigma"] = params.sigma
                    st.session_state["live_S0"] = params.S0
                    st.success(f"μ={params.mu:.2%}  σ={params.sigma:.2%}  S₀={params.S0:.2f}")
                except Exception as e:
                    st.error(f"Failed: {e}")

    st.markdown("---")
    st.markdown("**Asset Parameters**")

    default_mu    = st.session_state.get("live_mu", 0.10)
    default_sigma = st.session_state.get("live_sigma", 0.22)
    default_S0    = st.session_state.get("live_S0", 185.50)

    S0    = st.number_input("Initial Price S₀ ($)", min_value=1.0, max_value=10000.0, value=default_S0, step=1.0)
    mu    = st.slider("Drift μ (annualized)", -0.30, 0.60, default_mu, 0.01, format="%.2f")
    sigma = st.slider("Volatility σ (annualized)", 0.01, 1.0, default_sigma, 0.01, format="%.2f")

    st.markdown("---")
    st.markdown("**Simulation**")
    T       = st.slider("Time horizon T (years)", 0.25, 5.0, 1.0, 0.25)
    n_steps = st.select_slider("Steps", [63, 126, 252, 504], value=252,
                                format_func=lambda x: f"{x} ({'qtrly' if x==63 else 'semi' if x==126 else 'daily' if x==252 else '2×daily'})")
    n_paths = st.select_slider("Paths", [500, 1000, 2000, 5000], value=1000)
    seed    = st.number_input("Seed", min_value=0, max_value=9999, value=42)

    if use_heston:
        st.markdown("---")
        st.markdown("**Heston Parameters**")
        V0    = st.slider("Initial variance V₀", 0.01, 0.25, sigma**2, 0.005, format="%.3f",
                          help="σ₀ = √V₀")
        kappa = st.slider("Mean-reversion κ", 0.1, 10.0, 2.0, 0.1)
        theta = st.slider("Long-run variance θ", 0.01, 0.25, sigma**2, 0.005, format="%.3f",
                          help="σ_∞ = √θ")
        xi    = st.slider("Vol-of-vol ξ", 0.01, 1.5, 0.30, 0.01)
        rho   = st.slider("Correlation ρ", -0.99, 0.99, -0.70, 0.01,
                          help="Negative ρ = leverage effect")
        feller = 2 * kappa * theta > xi**2
        if feller:
            st.success(f"Feller: 2κθ={2*kappa*theta:.3f} > ξ²={xi**2:.3f} ✓")
        else:
            st.warning(f"Feller violated: variance may hit zero")

    st.markdown("---")
    st.markdown("**Black-Scholes Options**")
    K_offset  = st.slider("Strike offset from S₀ (%)", -20, 20, 0, 1)
    r         = st.slider("Risk-free rate r", 0.0, 0.10, 0.045, 0.005, format="%.3f")
    bs_T      = st.slider("Option expiry (years)", 0.1, 2.0, 0.5, 0.1)
    opt_type  = st.radio("Option type", ["call", "put"], horizontal=True)

# ══════════════════════════════════════════════════════════════════════════════
# RUN SIMULATION
# ══════════════════════════════════════════════════════════════════════════════
K = S0 * (1 + K_offset / 100)

if not use_heston:
    config = GBMConfig(S0=S0, mu=mu, sigma=sigma, T=T,
                       n_steps=n_steps, n_paths=n_paths, seed=int(seed))
    with st.spinner("Simulating GBM paths..."):
        times, paths = simulate_gbm(config)
    stats   = path_statistics(paths)
    term    = final_prices(paths)
    summary = summarize_simulation(term, S0, T)
else:
    hconfig = HestonConfig(S0=S0, V0=V0, mu=mu, kappa=kappa, theta=theta,
                           xi=xi, rho=rho, T=T, n_steps=n_steps,
                           n_paths=n_paths, seed=int(seed))
    with st.spinner("Simulating Heston paths..."):
        times, paths, var_paths = simulate_heston(hconfig)
    stats   = heston_path_statistics(paths, var_paths)
    term    = paths[:, -1]
    summary = summarize_simulation(term, S0, T)

spec   = OptionSpec(S=S0, K=K, r=r, sigma=sigma, T=bs_T, option_type=opt_type)
result = price_option(spec)

# ══════════════════════════════════════════════════════════════════════════════
# METRICS ROW
# ══════════════════════════════════════════════════════════════════════════════
m1, m2, m3, m4, m5, m6 = st.columns(6)
m1.metric("Mean Final", f"${summary.mean_final:.2f}",
          f"{(summary.mean_final/S0-1)*100:+.1f}%")
m2.metric("Median Final", f"${summary.median_final:.2f}",
          f"{(summary.median_final/S0-1)*100:+.1f}%")
m3.metric("Prob(Profit)", f"{summary.prob_profit:.1%}")
m4.metric("VaR 95%", f"${summary.var_95:.2f}",
          f"-${S0-summary.var_95:.2f}", delta_color="inverse")
m5.metric("VaR 99%", f"${summary.var_99:.2f}",
          f"-${S0-summary.var_99:.2f}", delta_color="inverse")
m6.metric(f"BS {opt_type.upper()} Price", f"${result.price:.4f}",
          f"Δ={result.delta:+.3f}")

st.markdown("<div style='margin-top:1rem'></div>", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# TABS
# ══════════════════════════════════════════════════════════════════════════════
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Price Paths", "📉 Distributions", "🎯 Options Pricer", "🔢 Greeks"
])

# ── TAB 1: Price paths ────────────────────────────────────────────────────────
with tab1:
    fig, ax = _fig(11, 5)

    n_show = min(80, n_paths)
    rng_show = np.random.default_rng(0)
    idx = rng_show.choice(n_paths, n_show, replace=False)

    for i in idx:
        ax.plot(times, paths[i], color=STYLE["blue"], alpha=0.12, lw=0.6)

    ax.fill_between(times, stats["p05"], stats["p95"],
                    color=STYLE["blue"], alpha=0.10, label="5–95th pct")
    ax.fill_between(times, stats["p25"], stats["p75"],
                    color=STYLE["blue"], alpha=0.16, label="25–75th pct")
    ax.plot(times, stats["mean"], color=STYLE["blue"], lw=2.0,
            label=f"Mean  ${stats['mean'][-1]:.2f}")
    ax.axhline(summary.var_95, color=STYLE["yellow"], lw=0.9, ls=":",
               label=f"VaR 95%  ${summary.var_95:.2f}")
    ax.axhline(summary.var_99, color=STYLE["red"], lw=0.9, ls=":",
               label=f"VaR 99%  ${summary.var_99:.2f}")

    model_label = "Heston" if use_heston else "GBM"
    ax.set_title(f"{model_label} Price Paths  ·  μ={mu:.2%}  σ={sigma:.2%}  T={T:.1f}y  N={n_paths:,}",
                 fontfamily="monospace", fontsize=10, pad=10)
    ax.set_xlabel("Time (years)", fontfamily="monospace")
    ax.set_ylabel("Price ($)", fontfamily="monospace")
    ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))
    ax.legend(loc="upper left", fontsize=8, facecolor=STYLE["surface"],
              edgecolor=STYLE["grid"], labelcolor=STYLE["text"], framealpha=0.5)
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    st.download_button("⬇ Download chart", _to_bytes(fig), "price_paths.png", "image/png")
    plt.close(fig)

    if use_heston:
        st.markdown("**Instantaneous Volatility Paths**")
        fig2, ax2 = _fig(11, 3.5)
        vol_paths_show = np.sqrt(np.maximum(var_paths[idx], 0))
        for i in range(len(idx)):
            ax2.plot(times, vol_paths_show[i], color=STYLE["purple"], alpha=0.12, lw=0.6)
        ax2.plot(times, stats["vol_mean"], color=STYLE["purple"], lw=2.0,
                 label=f"Mean vol  {stats['vol_mean'][-1]:.2%}")
        ax2.fill_between(times, stats["vol_p05"], stats["vol_p95"],
                         color=STYLE["purple"], alpha=0.12, label="5–95th pct")
        ax2.axhline(np.sqrt(theta), color=STYLE["yellow"], lw=0.9, ls="--",
                    label=f"Long-run vol √θ = {np.sqrt(theta):.2%}")
        ax2.set_xlabel("Time (years)", fontfamily="monospace")
        ax2.set_ylabel("Instantaneous Vol", fontfamily="monospace")
        ax2.set_title("Stochastic Volatility Paths (Heston CIR)", fontfamily="monospace", fontsize=10)
        ax2.yaxis.set_major_formatter(mticker.PercentFormatter(1.0, decimals=0))
        ax2.legend(fontsize=8, facecolor=STYLE["surface"], edgecolor=STYLE["grid"],
                   labelcolor=STYLE["text"], framealpha=0.5)
        fig2.tight_layout()
        st.pyplot(fig2, use_container_width=True)
        plt.close(fig2)

# ── TAB 2: Distributions ─────────────────────────────────────────────────────
with tab2:
    fig, (ax_l, ax_r) = _fig2(13, 5)

    # Log returns of simulated paths (all paths, first differences of log)
    sim_log_ret = np.diff(np.log(paths), axis=1).flatten()
    ax_l.hist(sim_log_ret, bins=100, density=True,
              color=STYLE["blue"], alpha=0.55, label="Simulated log returns")

    from scipy.stats import norm as sp_norm
    x = np.linspace(np.percentile(sim_log_ret, 0.5), np.percentile(sim_log_ret, 99.5), 300)
    ax_l.plot(x, sp_norm.pdf(x, sim_log_ret.mean(), sim_log_ret.std()),
              color=STYLE["red"], lw=1.8, label="Normal fit")
    ax_l.set_xlabel("Log return", fontfamily="monospace")
    ax_l.set_ylabel("Density", fontfamily="monospace")
    ax_l.set_title("Log-Return Distribution", fontfamily="monospace", fontsize=10)
    ax_l.legend(fontsize=8, facecolor=STYLE["surface"], edgecolor=STYLE["grid"],
                labelcolor=STYLE["text"], framealpha=0.5)

    # Terminal price distribution
    ax_r.hist(term, bins=80, density=True, color=STYLE["green"],
              alpha=0.55, label="Terminal prices")
    ax_r.axvline(summary.var_95, color=STYLE["yellow"], lw=1.2, ls="--",
                 label=f"VaR 95% ${summary.var_95:.2f}")
    ax_r.axvline(summary.var_99, color=STYLE["red"], lw=1.2, ls="--",
                 label=f"VaR 99% ${summary.var_99:.2f}")
    ax_r.axvline(summary.mean_final, color=STYLE["blue"], lw=1.5, ls="-",
                 label=f"Mean ${summary.mean_final:.2f}")
    ax_r.set_xlabel("Terminal price ($)", fontfamily="monospace")
    ax_r.set_ylabel("Density", fontfamily="monospace")
    ax_r.set_title("Terminal Price Distribution", fontfamily="monospace", fontsize=10)
    ax_r.xaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))
    ax_r.legend(fontsize=8, facecolor=STYLE["surface"], edgecolor=STYLE["grid"],
                labelcolor=STYLE["text"], framealpha=0.5)

    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    # Stats table
    st.markdown("**Summary Statistics**")
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown(f"""
| Metric | Value |
|--------|-------|
| Initial Price | ${summary.S0:.2f} |
| Mean Final | ${summary.mean_final:.2f} |
| Median Final | ${summary.median_final:.2f} |
| Std Dev | ${summary.std_final:.2f} |
| Annlzd Return | {summary.annualized_return:.2%} |
""")
    with col_b:
        st.markdown(f"""
| Risk Metric | Value |
|-------------|-------|
| VaR 95% | ${summary.var_95:.2f} (loss: ${S0-summary.var_95:.2f}) |
| VaR 99% | ${summary.var_99:.2f} (loss: ${S0-summary.var_99:.2f}) |
| CVaR 95% | ${summary.cvar_95:.2f} |
| CVaR 99% | ${summary.cvar_99:.2f} |
| Prob(Profit) | {summary.prob_profit:.1%} |
""")

# ── TAB 3: Options Pricer ────────────────────────────────────────────────────
with tab3:
    col_left, col_right = st.columns([2, 1])

    with col_left:
        spots, bs_prices, intrinsic = price_over_spot(spec)
        fig, ax = _fig(9, 5)
        color = STYLE["blue"] if opt_type == "call" else STYLE["red"]

        ax.plot(spots, bs_prices, color=color, lw=2.2, label=f"BS {opt_type} price")
        ax.plot(spots, intrinsic, color=STYLE["muted"], lw=1.2, ls="--", label="Intrinsic value")
        ax.fill_between(spots, intrinsic, bs_prices, color=color, alpha=0.10, label="Time value")
        ax.axvline(S0, color=STYLE["green"], lw=0.9, ls=":", label=f"S₀ = ${S0:.2f}")
        ax.axvline(K,  color=STYLE["muted"], lw=0.8, ls="-.", alpha=0.7, label=f"K = ${K:.2f}")
        ax.scatter([S0], [result.price], color=STYLE["green"], zorder=6, s=70)
        ax.text(S0 + (spots[-1]-spots[0])*0.01, result.price,
                f" ${result.price:.2f}", color=STYLE["green"],
                fontsize=9, fontfamily="monospace", va="center")
        ax.set_xlabel("Underlying price ($)", fontfamily="monospace")
        ax.set_ylabel("Option value ($)", fontfamily="monospace")
        ax.set_title(f"European {opt_type.capitalize()}  ·  K=${K:.0f}  T={bs_T:.2f}y  σ={sigma:.1%}  r={r:.2%}",
                     fontfamily="monospace", fontsize=10)
        ax.set_ylim(bottom=0)
        ax.xaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))
        ax.legend(fontsize=8, facecolor=STYLE["surface"], edgecolor=STYLE["grid"],
                  labelcolor=STYLE["text"], framealpha=0.5)
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with col_right:
        moneyness = "ATM" if abs(K_offset) < 2 else ("OTM" if (opt_type=="call" and K>S0) or (opt_type=="put" and K<S0) else "ITM")
        st.markdown(f"### {opt_type.upper()} · {moneyness}")
        st.markdown(f"""
| | |
|--|--|
| **Price** | `${result.price:.4f}` |
| **Delta Δ** | `{result.delta:+.4f}` |
| **Gamma Γ** | `{result.gamma:.4f}` |
| **Vega ν** | `{result.vega:.4f}` /vol-pt |
| **Theta Θ** | `{result.theta:.4f}` /day |
| **Rho ρ** | `{result.rho:.4f}` /rate-pt |
| **d₁** | `{result.d1:.4f}` |
| **d₂** | `{result.d2:.4f}` |
""")
        st.markdown("---")
        st.markdown(f"""
**Breakeven** at expiry:
`${K + result.price:.2f}` {"↑" if opt_type=="call" else "↓"}

**Delta interpretation:**
For every $1 move in S, the option changes by `${result.delta:.3f}`
""")

# ── TAB 4: Greeks ────────────────────────────────────────────────────────────
with tab4:
    spot_range = np.linspace(0.5 * K, 1.5 * K, 200)

    deltas, gammas, vegas, thetas = [], [], [], []
    for s in spot_range:
        r2 = price_option(OptionSpec(S=float(s), K=K, r=r, sigma=sigma,
                                     T=bs_T, option_type=opt_type))
        deltas.append(r2.delta)
        gammas.append(r2.gamma)
        vegas.append(r2.vega)
        thetas.append(r2.theta)

    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    fig.patch.set_facecolor(STYLE["bg"])
    greek_data = [
        (axes[0,0], deltas, STYLE["blue"],   "Delta (Δ)",  "∂V/∂S"),
        (axes[0,1], gammas, STYLE["yellow"],  "Gamma (Γ)",  "∂²V/∂S²"),
        (axes[1,0], vegas,  STYLE["green"],   "Vega (ν)",   "∂V/∂σ per vol-pt"),
        (axes[1,1], thetas, STYLE["red"],     "Theta (Θ)",  "∂V/∂t per day"),
    ]
    for ax, data, color, title, ylabel in greek_data:
        ax.set_facecolor(STYLE["surface"])
        ax.tick_params(colors=STYLE["muted"], labelsize=8)
        for spine in ax.spines.values():
            spine.set_color(STYLE["grid"])
        ax.grid(True, color=STYLE["grid"], lw=0.5, ls="--", alpha=0.7)
        ax.plot(spot_range, data, color=color, lw=2.0)
        ax.axvline(S0, color=STYLE["green"], lw=0.8, ls=":", alpha=0.9)
        ax.axvline(K,  color=STYLE["muted"], lw=0.7, ls="-.", alpha=0.6)
        ax.set_title(title, fontfamily="monospace", fontsize=9, color=STYLE["text"])
        ax.set_ylabel(ylabel, fontfamily="monospace", fontsize=8, color=STYLE["muted"])
        ax.xaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))
        ax.xaxis.label.set_color(STYLE["text"])

    fig.suptitle(f"Greeks vs Underlying  ·  {opt_type.capitalize()}  K=${K:.0f}  T={bs_T:.2f}y  σ={sigma:.1%}",
                 fontfamily="monospace", fontsize=10, color=STYLE["text"])
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    st.download_button("⬇ Download Greeks chart", _to_bytes(fig), "greeks.png", "image/png")
    plt.close(fig)

# ── Footer ───────────────────────────────────────────────────────────────────
st.markdown("""
<hr style="margin-top:2rem"/>
<p style="color:#8b949e; font-family:'IBM Plex Mono',monospace; font-size:0.7rem; text-align:center;">
GBM · Heston · Black-Scholes · Monte Carlo · VaR · CVaR
</p>
""", unsafe_allow_html=True)