"""
Publication-quality visualizations for the GBM simulator.

All figures use a consistent dark quant-finance aesthetic and are saved
to the /output directory by default. Each function returns the Figure
object so callers can further customize or embed in Streamlit.
"""

from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from matplotlib.figure import Figure
from numpy.typing import NDArray

from .analytics import SimulationSummary
from .black_scholes import BSResult, OptionSpec
from .estimator import EstimatedParams
from .gbm import GBMConfig

# ---------------------------------------------------------------------------
# Style constants — single source of truth for visual identity
# ---------------------------------------------------------------------------
_STYLE = {
    "bg": "#0d1117",
    "surface": "#161b22",
    "grid": "#21262d",
    "text": "#e6edf3",
    "text_muted": "#8b949e",
    "accent": "#58a6ff",         # mean path / primary
    "accent_warm": "#f78166",    # put / bearish
    "accent_green": "#3fb950",   # profit / bullish
    "accent_yellow": "#d29922",  # VaR bands
    "band_fill_alpha": 0.12,
    "path_alpha": 0.18,
    "path_lw": 0.6,
    "dpi": 150,
}

_FONT_FAMILY = "monospace"


def _apply_style(fig: Figure, axes: Sequence) -> None:
    """Apply consistent dark theme to a figure and all its axes."""
    fig.patch.set_facecolor(_STYLE["bg"])
    for ax in axes:
        ax.set_facecolor(_STYLE["surface"])
        ax.tick_params(colors=_STYLE["text_muted"], labelsize=8)
        ax.xaxis.label.set_color(_STYLE["text"])
        ax.yaxis.label.set_color(_STYLE["text"])
        ax.title.set_color(_STYLE["text"])
        for spine in ax.spines.values():
            spine.set_color(_STYLE["grid"])
        ax.grid(True, color=_STYLE["grid"], linewidth=0.5, linestyle="--", alpha=0.7)


def _save(fig: Figure, filename: str, output_dir: Path) -> Path:
    """Save figure to output directory and return the path."""
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / filename
    fig.savefig(path, dpi=_STYLE["dpi"], bbox_inches="tight", facecolor=fig.get_facecolor())
    return path


# ---------------------------------------------------------------------------
# 1. Price path fan chart
# ---------------------------------------------------------------------------

def plot_price_paths(
    times: NDArray[np.float64],
    paths: NDArray[np.float64],
    stats: dict[str, NDArray[np.float64]],
    config: GBMConfig,
    summary: SimulationSummary,
    max_paths_shown: int = 80,
    output_dir: Path = Path("output"),
) -> Figure:
    """Plot simulated GBM price paths as a fan chart.

    Displays individual paths, percentile bands, and the mean path,
    with VaR levels annotated on the right axis.

    Parameters
    ----------
    times : NDArray[np.float64]
        Time grid from :func:`simulate_gbm`.
    paths : NDArray[np.float64]
        Full path array from :func:`simulate_gbm`.
    stats : dict
        Cross-sectional statistics from :func:`path_statistics`.
    config : GBMConfig
        Simulation configuration (for title/labels).
    summary : SimulationSummary
        Terminal statistics (for VaR annotation).
    max_paths_shown : int, optional
        Cap on individual paths plotted (default 80).
    output_dir : Path, optional
        Directory to save the figure.

    Returns
    -------
    Figure
        The matplotlib Figure.
    """
    fig, ax = plt.subplots(figsize=(12, 6))
    _apply_style(fig, [ax])

    n_show = min(max_paths_shown, paths.shape[0])
    idx = np.random.default_rng(0).choice(paths.shape[0], n_show, replace=False)

    # Individual paths
    for i in idx:
        ax.plot(times, paths[i], color=_STYLE["accent"], alpha=_STYLE["path_alpha"],
                linewidth=_STYLE["path_lw"])

    # Confidence bands
    ax.fill_between(times, stats["p05"], stats["p95"],
                    color=_STYLE["accent"], alpha=_STYLE["band_fill_alpha"],
                    label="5th–95th pct")
    ax.fill_between(times, stats["p25"], stats["p75"],
                    color=_STYLE["accent"], alpha=_STYLE["band_fill_alpha"] * 1.5,
                    label="25th–75th pct")

    # Mean and median
    ax.plot(times, stats["mean"], color=_STYLE["accent"], linewidth=2.0,
            label=f"Mean  ${stats['mean'][-1]:.2f}", zorder=5)
    ax.plot(times, stats["median"], color=_STYLE["accent_green"], linewidth=1.2,
            linestyle="--", label=f"Median ${stats['median'][-1]:.2f}", zorder=5)

    # VaR horizontal reference lines at T
    ax.axhline(summary.var_95, color=_STYLE["accent_yellow"], linewidth=0.8,
               linestyle=":", alpha=0.8, label=f"VaR 95%  ${summary.var_95:.2f}")
    ax.axhline(summary.var_99, color=_STYLE["accent_warm"], linewidth=0.8,
               linestyle=":", alpha=0.8, label=f"VaR 99%  ${summary.var_99:.2f}")

    # Labels
    ax.set_xlabel(f"Time (years)", fontfamily=_FONT_FAMILY)
    ax.set_ylabel("Price ($)", fontfamily=_FONT_FAMILY)
    ax.set_title(
        f"GBM Price Paths  ·  μ={config.mu:.2%}  σ={config.sigma:.2%}  "
        f"T={config.T:.1f}y  N={config.n_paths:,} paths",
        fontfamily=_FONT_FAMILY, fontsize=11, pad=12,
    )
    ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))
    legend = ax.legend(loc="upper left", framealpha=0.3, fontsize=8,
                       facecolor=_STYLE["surface"], edgecolor=_STYLE["grid"],
                       labelcolor=_STYLE["text"])

    fig.tight_layout()
    _save(fig, "price_paths.png", output_dir)
    return fig


# ---------------------------------------------------------------------------
# 2. Terminal price distribution + historical return distribution
# ---------------------------------------------------------------------------

def plot_return_distribution(
    log_returns_hist: NDArray[np.float64],
    final_prices: NDArray[np.float64],
    params: EstimatedParams,
    summary: SimulationSummary,
    output_dir: Path = Path("output"),
) -> Figure:
    """Side-by-side: historical log-return distribution vs simulated terminal prices.

    Parameters
    ----------
    log_returns_hist : NDArray[np.float64]
        Historical daily log returns from :func:`estimate_parameters`.
    final_prices : NDArray[np.float64]
        Simulated terminal prices from :func:`final_prices`.
    params : EstimatedParams
        Estimated parameters (for normal overlay).
    summary : SimulationSummary
        Summary stats (for VaR annotation).
    output_dir : Path, optional
        Directory to save the figure.

    Returns
    -------
    Figure
    """
    from scipy.stats import norm as sp_norm

    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(14, 5))
    _apply_style(fig, [ax_left, ax_right])

    # --- Left: Historical log returns with normal overlay ---
    ax_left.hist(log_returns_hist, bins=80, density=True,
                 color=_STYLE["accent"], alpha=0.55, label="Historical log returns")

    x_ret = np.linspace(log_returns_hist.min(), log_returns_hist.max(), 300)
    fitted_pdf = sp_norm.pdf(x_ret, loc=params.daily_mean, scale=params.daily_std)
    ax_left.plot(x_ret, fitted_pdf, color=_STYLE["accent_warm"], linewidth=1.8,
                 label=f"N(μ={params.daily_mean:.5f}, σ={params.daily_std:.4f})")

    ax_left.set_xlabel("Daily log return", fontfamily=_FONT_FAMILY)
    ax_left.set_ylabel("Density", fontfamily=_FONT_FAMILY)
    ax_left.set_title(f"{params.ticker} Historical Returns ({params.period})",
                      fontfamily=_FONT_FAMILY, fontsize=10)
    ax_left.legend(fontsize=8, facecolor=_STYLE["surface"],
                   edgecolor=_STYLE["grid"], labelcolor=_STYLE["text"], framealpha=0.4)

    # --- Right: Simulated terminal price distribution ---
    ax_right.hist(final_prices, bins=100, density=True,
                  color=_STYLE["accent_green"], alpha=0.55, label="Simulated terminal prices")

    # Log-normal theoretical overlay
    ln_mu = np.log(params.S0) + (params.mu - 0.5 * params.sigma**2)
    ln_sigma = params.sigma
    from scipy.stats import lognorm
    x_price = np.linspace(np.percentile(final_prices, 0.5),
                          np.percentile(final_prices, 99.5), 300)
    pdf_ln = lognorm.pdf(x_price, s=ln_sigma, scale=np.exp(ln_mu))
    ax_right.plot(x_price, pdf_ln, color=_STYLE["accent"], linewidth=1.8,
                  label="Log-normal (theoretical)")

    # VaR shading
    var95 = summary.var_95
    var99 = summary.var_99
    tail_prices_95 = final_prices[final_prices <= var95]
    ax_right.axvline(var95, color=_STYLE["accent_yellow"], linewidth=1.0,
                     linestyle="--", label=f"VaR 95% = ${var95:.2f}")
    ax_right.axvline(var99, color=_STYLE["accent_warm"], linewidth=1.0,
                     linestyle="--", label=f"VaR 99% = ${var99:.2f}")

    ax_right.set_xlabel("Terminal price ($)", fontfamily=_FONT_FAMILY)
    ax_right.set_ylabel("Density", fontfamily=_FONT_FAMILY)
    ax_right.set_title("Simulated Terminal Price Distribution",
                        fontfamily=_FONT_FAMILY, fontsize=10)
    ax_right.xaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))
    ax_right.legend(fontsize=8, facecolor=_STYLE["surface"],
                    edgecolor=_STYLE["grid"], labelcolor=_STYLE["text"], framealpha=0.4)

    fig.suptitle(
        f"Return & Price Distributions  ·  {params.ticker}  "
        f"μ={params.mu:.2%}  σ={params.sigma:.2%}",
        fontfamily=_FONT_FAMILY, fontsize=11, color=_STYLE["text"], y=1.01,
    )
    fig.tight_layout()
    _save(fig, "return_distribution.png", output_dir)
    return fig


# ---------------------------------------------------------------------------
# 3. Option payoff diagram (hockey stick + BS curve)
# ---------------------------------------------------------------------------

def plot_option_payoff(
    spec: OptionSpec,
    spots: NDArray[np.float64],
    bs_prices: NDArray[np.float64],
    intrinsic: NDArray[np.float64],
    result: BSResult,
    output_dir: Path = Path("output"),
) -> Figure:
    """Plot Black-Scholes option value vs underlying (hockey stick + BS curve).

    Parameters
    ----------
    spec : OptionSpec
        Option specification.
    spots : NDArray[np.float64]
        Spot price range from :func:`price_over_spot`.
    bs_prices : NDArray[np.float64]
        BS option values over the spot range.
    intrinsic : NDArray[np.float64]
        Intrinsic (payoff) values over the spot range.
    result : BSResult
        BS result at current spot (for annotation).
    output_dir : Path

    Returns
    -------
    Figure
    """
    fig, ax = plt.subplots(figsize=(10, 5))
    _apply_style(fig, [ax])

    label = spec.option_type.capitalize()
    color_bs = _STYLE["accent"] if spec.option_type == "call" else _STYLE["accent_warm"]

    ax.plot(spots, bs_prices, color=color_bs, linewidth=2.0,
            label=f"BS {label} price")
    ax.plot(spots, intrinsic, color=_STYLE["text_muted"], linewidth=1.2,
            linestyle="--", label="Intrinsic value")

    # Time value = BS - intrinsic
    ax.fill_between(spots, intrinsic, bs_prices,
                    color=color_bs, alpha=0.12, label="Time value")

    # Annotate current spot
    ax.axvline(spec.S, color=_STYLE["accent_green"], linewidth=0.9,
               linestyle=":", label=f"Current S = ${spec.S:.2f}")
    ax.axhline(result.price, color=_STYLE["accent_green"], linewidth=0.9,
               linestyle=":", alpha=0.6)
    ax.scatter([spec.S], [result.price], color=_STYLE["accent_green"],
               zorder=6, s=60)
    ax.text(spec.S + (spots[-1] - spots[0]) * 0.01, result.price,
            f" ${result.price:.2f}", color=_STYLE["accent_green"],
            fontsize=8, fontfamily=_FONT_FAMILY, va="center")

    # Strike
    ax.axvline(spec.K, color=_STYLE["text_muted"], linewidth=0.8,
               linestyle="-.", alpha=0.6, label=f"Strike K = ${spec.K:.2f}")

    ax.set_xlabel("Underlying price ($)", fontfamily=_FONT_FAMILY)
    ax.set_ylabel("Option value ($)", fontfamily=_FONT_FAMILY)
    ax.set_title(
        f"European {label}  ·  K=${spec.K:.0f}  T={spec.T:.2f}y  "
        f"σ={spec.sigma:.1%}  r={spec.r:.2%}",
        fontfamily=_FONT_FAMILY, fontsize=10, pad=10,
    )
    ax.set_ylim(bottom=0)
    ax.xaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))
    ax.legend(fontsize=8, facecolor=_STYLE["surface"],
              edgecolor=_STYLE["grid"], labelcolor=_STYLE["text"], framealpha=0.4)

    # Greeks annotation box
    greeks_text = (
        f"Δ = {result.delta:+.4f}\n"
        f"Γ = {result.gamma:.4f}\n"
        f"ν = {result.vega:.4f}/pt\n"
        f"Θ = {result.theta:.4f}/day\n"
        f"ρ = {result.rho:.4f}/pt"
    )
    ax.text(0.97, 0.97, greeks_text, transform=ax.transAxes,
            fontsize=8, fontfamily=_FONT_FAMILY, color=_STYLE["text"],
            va="top", ha="right",
            bbox=dict(boxstyle="round,pad=0.4", facecolor=_STYLE["surface"],
                      edgecolor=_STYLE["grid"], alpha=0.85))

    fig.tight_layout()
    _save(fig, f"option_payoff_{spec.option_type}.png", output_dir)
    return fig


# ---------------------------------------------------------------------------
# 4. Greeks sensitivity surface (Delta and Gamma vs spot)
# ---------------------------------------------------------------------------

def plot_greeks_vs_spot(
    spec: OptionSpec,
    spots: NDArray[np.float64],
    output_dir: Path = Path("output"),
) -> Figure:
    """Plot Delta and Gamma as functions of underlying price.

    Parameters
    ----------
    spec : OptionSpec
        Option specification (S field is swept over ``spots``).
    spots : NDArray[np.float64]
        Spot price range.
    output_dir : Path

    Returns
    -------
    Figure
    """
    from .black_scholes import price_option, OptionSpec as OS

    deltas, gammas = [], []
    for s in spots:
        r = price_option(OS(S=float(s), K=spec.K, r=spec.r, sigma=spec.sigma,
                            T=spec.T, option_type=spec.option_type, q=spec.q))
        deltas.append(r.delta)
        gammas.append(r.gamma)

    deltas = np.array(deltas)
    gammas = np.array(gammas)

    fig, (ax_delta, ax_gamma) = plt.subplots(1, 2, figsize=(12, 4))
    _apply_style(fig, [ax_delta, ax_gamma])

    color = _STYLE["accent"] if spec.option_type == "call" else _STYLE["accent_warm"]

    ax_delta.plot(spots, deltas, color=color, linewidth=2.0)
    ax_delta.axvline(spec.K, color=_STYLE["text_muted"], linewidth=0.8,
                     linestyle="-.", alpha=0.6)
    ax_delta.axvline(spec.S, color=_STYLE["accent_green"], linewidth=0.9,
                     linestyle=":", alpha=0.9)
    ax_delta.set_xlabel("Spot price ($)", fontfamily=_FONT_FAMILY)
    ax_delta.set_ylabel("Delta (Δ)", fontfamily=_FONT_FAMILY)
    ax_delta.set_title(f"Delta — {spec.option_type.capitalize()}",
                       fontfamily=_FONT_FAMILY, fontsize=10)
    ax_delta.xaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))

    ax_gamma.plot(spots, gammas, color=_STYLE["accent_yellow"], linewidth=2.0)
    ax_gamma.axvline(spec.K, color=_STYLE["text_muted"], linewidth=0.8,
                     linestyle="-.", alpha=0.6)
    ax_gamma.axvline(spec.S, color=_STYLE["accent_green"], linewidth=0.9,
                     linestyle=":", alpha=0.9)
    ax_gamma.set_xlabel("Spot price ($)", fontfamily=_FONT_FAMILY)
    ax_gamma.set_ylabel("Gamma (Γ)", fontfamily=_FONT_FAMILY)
    ax_gamma.set_title(f"Gamma — {spec.option_type.capitalize()}",
                       fontfamily=_FONT_FAMILY, fontsize=10)
    ax_gamma.xaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))

    fig.suptitle(
        f"Greeks vs Underlying  ·  K=${spec.K:.0f}  T={spec.T:.2f}y  σ={spec.sigma:.1%}",
        fontfamily=_FONT_FAMILY, fontsize=11, color=_STYLE["text"],
    )
    fig.tight_layout()
    _save(fig, f"greeks_{spec.option_type}.png", output_dir)
    return fig
