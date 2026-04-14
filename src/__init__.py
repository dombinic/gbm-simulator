"""
GBM Simulator — quant finance portfolio project.

Modules
-------
gbm            Geometric Brownian Motion path simulation
estimator      Parameter estimation from historical price data
black_scholes  European option pricing and Greeks via Black-Scholes
analytics      VaR, CVaR, and summary statistics
visualizer     Publication-quality matplotlib figures
"""

from .gbm import GBMConfig, simulate_gbm, final_prices, path_statistics
from .heston import HestonConfig, simulate_heston, heston_path_statistics
from .estimator import EstimatedParams, estimate_parameters, estimate_from_prices
from .black_scholes import OptionSpec, BSResult, price_option, price_over_spot
from .analytics import SimulationSummary, summarize_simulation, compute_var, compute_cvar
from .visualizer import (
    plot_price_paths,
    plot_return_distribution,
    plot_option_payoff,
    plot_greeks_vs_spot,
)

__all__ = [
    "GBMConfig", "simulate_gbm", "final_prices", "path_statistics",
    "EstimatedParams", "estimate_parameters", "estimate_from_prices",
    "OptionSpec", "BSResult", "price_option", "price_over_spot",
    "SimulationSummary", "summarize_simulation", "compute_var", "compute_cvar",
    "plot_price_paths", "plot_return_distribution", "plot_option_payoff",
    "plot_greeks_vs_spot",
]