"""
Geometric Brownian Motion (GBM) path simulator.

Implements the GBM stochastic differential equation:
    dS = μS dt + σS dW

using the exact discretization:
    S(t+dt) = S(t) * exp((μ - σ²/2)dt + σ√dt * Z),  Z ~ N(0,1)
"""

from dataclasses import dataclass
import numpy as np
from numpy.typing import NDArray


@dataclass
class GBMConfig:
    """Configuration for a GBM simulation run.

    Parameters
    ----------
    S0 : float
        Initial stock price.
    mu : float
        Annualized drift (e.g., 0.08 for 8% expected return).
    sigma : float
        Annualized volatility (e.g., 0.20 for 20% vol).
    T : float
        Time horizon in years (e.g., 1.0 for one year).
    n_steps : int
        Number of discrete time steps (e.g., 252 for daily over one year).
    n_paths : int
        Number of Monte Carlo paths to simulate.
    seed : int | None
        Random seed for reproducibility. None for non-deterministic.
    """

    S0: float
    mu: float
    sigma: float
    T: float
    n_steps: int
    n_paths: int
    seed: int | None = 42


def simulate_gbm(config: GBMConfig) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Simulate stock price paths under Geometric Brownian Motion.

    Uses the exact log-normal discretization to avoid Euler-Maruyama bias:
        S(t+dt) = S(t) * exp((μ - σ²/2)dt + σ√dt * Z)

    Parameters
    ----------
    config : GBMConfig
        Simulation parameters.

    Returns
    -------
    times : NDArray[np.float64]
        Array of shape (n_steps + 1,) containing the time grid in years.
    paths : NDArray[np.float64]
        Array of shape (n_paths, n_steps + 1) containing simulated price paths.
        paths[i, j] is the price of path i at time step j.

    Notes
    -----
    The exact discretization ensures S remains log-normally distributed at
    each step, which is the true solution to the GBM SDE.
    """
    rng = np.random.default_rng(config.seed)

    dt = config.T / config.n_steps
    times = np.linspace(0.0, config.T, config.n_steps + 1)

    # Drift and diffusion coefficients per time step
    drift = (config.mu - 0.5 * config.sigma**2) * dt
    diffusion = config.sigma * np.sqrt(dt)

    # Draw all random increments at once: shape (n_paths, n_steps)
    Z = rng.standard_normal((config.n_paths, config.n_steps))

    # Log-returns per step: shape (n_paths, n_steps)
    log_increments = drift + diffusion * Z

    # Cumulative sum gives log(S(t)/S0); prepend 0 for t=0
    log_paths = np.concatenate(
        [np.zeros((config.n_paths, 1)), np.cumsum(log_increments, axis=1)],
        axis=1,
    )

    paths = config.S0 * np.exp(log_paths)

    return times, paths


def final_prices(paths: NDArray[np.float64]) -> NDArray[np.float64]:
    """Extract the terminal price from each simulated path.

    Parameters
    ----------
    paths : NDArray[np.float64]
        Array of shape (n_paths, n_steps + 1) from :func:`simulate_gbm`.

    Returns
    -------
    NDArray[np.float64]
        Array of shape (n_paths,) containing each path's final price.
    """
    return paths[:, -1]


def path_statistics(
    paths: NDArray[np.float64],
) -> dict[str, NDArray[np.float64]]:
    """Compute cross-sectional statistics at each time step.

    Parameters
    ----------
    paths : NDArray[np.float64]
        Array of shape (n_paths, n_steps + 1) from :func:`simulate_gbm`.

    Returns
    -------
    dict[str, NDArray[np.float64]]
        Dictionary with keys:
        - ``"mean"``   : cross-sectional mean at each step
        - ``"median"`` : cross-sectional median at each step
        - ``"p05"``    : 5th percentile (lower confidence band)
        - ``"p95"``    : 95th percentile (upper confidence band)
        - ``"p25"``    : 25th percentile
        - ``"p75"``    : 75th percentile
    """
    return {
        "mean": np.mean(paths, axis=0),
        "median": np.median(paths, axis=0),
        "p05": np.percentile(paths, 5, axis=0),
        "p95": np.percentile(paths, 95, axis=0),
        "p25": np.percentile(paths, 25, axis=0),
        "p75": np.percentile(paths, 75, axis=0),
    }
