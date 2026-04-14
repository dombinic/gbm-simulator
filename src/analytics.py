"""
Monte Carlo analytics: VaR, summary statistics, and return distribution metrics.

All analytics operate on the terminal price distribution from a GBM simulation.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass
class SimulationSummary:
    """Summary statistics from a completed GBM simulation.

    Parameters
    ----------
    S0 : float
        Initial price.
    mean_final : float
        Mean terminal price.
    median_final : float
        Median terminal price.
    std_final : float
        Standard deviation of terminal prices.
    var_95 : float
        Value at Risk at 95% confidence: 5th percentile loss from S0.
    var_99 : float
        Value at Risk at 99% confidence: 1st percentile loss from S0.
    cvar_95 : float
        Conditional VaR (Expected Shortfall) at 95%: mean loss beyond VaR-95.
    cvar_99 : float
        Conditional VaR at 99%.
    prob_profit : float
        Fraction of paths where terminal price > S0.
    p05 : float
        5th percentile of terminal prices.
    p25 : float
        25th percentile of terminal prices.
    p75 : float
        75th percentile of terminal prices.
    p95 : float
        95th percentile of terminal prices.
    annualized_return : float
        Annualized return implied by the mean terminal price.
    """

    S0: float
    mean_final: float
    median_final: float
    std_final: float
    var_95: float
    var_99: float
    cvar_95: float
    cvar_99: float
    prob_profit: float
    p05: float
    p25: float
    p75: float
    p95: float
    annualized_return: float

    def __str__(self) -> str:
        return (
            f"  Initial price   : {self.S0:>10.2f}\n"
            f"  Mean final      : {self.mean_final:>10.2f}\n"
            f"  Median final    : {self.median_final:>10.2f}\n"
            f"  Std dev         : {self.std_final:>10.2f}\n"
            f"  Prob(profit)    : {self.prob_profit:>9.1%}\n"
            f"  VaR 95%         : {self.var_95:>10.2f}  (${self.S0 - self.var_95:.2f} loss)\n"
            f"  VaR 99%         : {self.var_99:>10.2f}  (${self.S0 - self.var_99:.2f} loss)\n"
            f"  CVaR 95%        : {self.cvar_95:>10.2f}\n"
            f"  CVaR 99%        : {self.cvar_99:>10.2f}\n"
            f"  5th pct         : {self.p05:>10.2f}\n"
            f"  95th pct        : {self.p95:>10.2f}\n"
            f"  Annlzd return   : {self.annualized_return:>9.2%}"
        )


def compute_var(
    final_prices: NDArray[np.float64],
    confidence_level: float,
    S0: float,
) -> float:
    """Compute Value at Risk at a given confidence level.

    VaR is expressed as the portfolio value at the given percentile loss,
    i.e., the price below which (1 - confidence_level) fraction of outcomes fall.

    Parameters
    ----------
    final_prices : NDArray[np.float64]
        Array of simulated terminal prices.
    confidence_level : float
        Confidence level in (0, 1), e.g., 0.95 for 95% VaR.
    S0 : float
        Initial price (used to express VaR as a level, not just a percentile).

    Returns
    -------
    float
        The price at the (1 - confidence_level) percentile.
        Loss = S0 - VaR.
    """
    percentile = (1.0 - confidence_level) * 100.0
    return float(np.percentile(final_prices, percentile))


def compute_cvar(
    final_prices: NDArray[np.float64],
    confidence_level: float,
) -> float:
    """Compute Conditional VaR (Expected Shortfall) at a given confidence level.

    CVaR is the expected loss given that the loss exceeds VaR.
    It is a coherent risk measure, unlike plain VaR.

    Parameters
    ----------
    final_prices : NDArray[np.float64]
        Array of simulated terminal prices.
    confidence_level : float
        Confidence level in (0, 1), e.g., 0.95.

    Returns
    -------
    float
        Mean terminal price in the worst (1 - confidence_level) fraction of outcomes.
    """
    percentile = (1.0 - confidence_level) * 100.0
    cutoff = np.percentile(final_prices, percentile)
    tail_prices = final_prices[final_prices <= cutoff]
    return float(np.mean(tail_prices)) if len(tail_prices) > 0 else float(cutoff)


def summarize_simulation(
    final_prices: NDArray[np.float64],
    S0: float,
    T: float,
) -> SimulationSummary:
    """Compute comprehensive summary statistics for a simulation run.

    Parameters
    ----------
    final_prices : NDArray[np.float64]
        Array of shape (n_paths,) containing terminal prices.
    S0 : float
        Initial stock price.
    T : float
        Time horizon in years (used to annualize return).

    Returns
    -------
    SimulationSummary
        Full summary dataclass.
    """
    mean_final = float(np.mean(final_prices))
    # Annualized return implied by mean terminal price
    annualized_return = (mean_final / S0) ** (1.0 / T) - 1.0 if T > 0 else 0.0

    return SimulationSummary(
        S0=S0,
        mean_final=mean_final,
        median_final=float(np.median(final_prices)),
        std_final=float(np.std(final_prices, ddof=1)),
        var_95=compute_var(final_prices, 0.95, S0),
        var_99=compute_var(final_prices, 0.99, S0),
        cvar_95=compute_cvar(final_prices, 0.95),
        cvar_99=compute_cvar(final_prices, 0.99),
        prob_profit=float(np.mean(final_prices > S0)),
        p05=float(np.percentile(final_prices, 5)),
        p25=float(np.percentile(final_prices, 25)),
        p75=float(np.percentile(final_prices, 75)),
        p95=float(np.percentile(final_prices, 95)),
        annualized_return=float(annualized_return),
    )


def log_return_stats(log_returns: NDArray[np.float64]) -> dict[str, float]:
    """Compute descriptive statistics of a log-return series.

    Parameters
    ----------
    log_returns : NDArray[np.float64]
        Array of daily log returns.

    Returns
    -------
    dict[str, float]
        Dictionary with keys: mean, std, skewness, kurtosis (excess),
        min, max, p05, p95.
    """
    from scipy.stats import skew, kurtosis

    return {
        "mean": float(np.mean(log_returns)),
        "std": float(np.std(log_returns, ddof=1)),
        "skewness": float(skew(log_returns)),
        "excess_kurtosis": float(kurtosis(log_returns)),  # Fisher: normal = 0
        "min": float(np.min(log_returns)),
        "max": float(np.max(log_returns)),
        "p05": float(np.percentile(log_returns, 5)),
        "p95": float(np.percentile(log_returns, 95)),
    }
