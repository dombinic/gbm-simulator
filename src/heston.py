"""
Heston Stochastic Volatility Model simulator.

The Heston model extends GBM by making volatility itself stochastic,
driven by a mean-reverting CIR process:

    dS = μS dt + √V · S · dW_S
    dV = κ(θ - V) dt + ξ√V · dW_V
    dW_S · dW_V = ρ dt

where:
    V  = instantaneous variance (σ² is now time-varying)
    κ  = mean-reversion speed of variance
    θ  = long-run mean variance
    ξ  = vol-of-vol (volatility of variance)
    ρ  = correlation between asset and variance shocks

This produces the volatility smile/skew observed in real markets,
which constant-vol GBM cannot capture.
"""

from dataclasses import dataclass
import numpy as np
from numpy.typing import NDArray


@dataclass
class HestonConfig:
    """Configuration for a Heston model simulation.

    Parameters
    ----------
    S0 : float
        Initial stock price.
    V0 : float
        Initial variance (e.g. 0.04 = 20% initial vol).
    mu : float
        Annualized drift of the stock.
    kappa : float
        Mean-reversion speed of variance (e.g. 2.0).
    theta : float
        Long-run mean variance (e.g. 0.04 = 20% long-run vol).
    xi : float
        Vol-of-vol — volatility of the variance process (e.g. 0.3).
    rho : float
        Correlation between stock and variance shocks (typically negative,
        e.g. -0.7, capturing the leverage effect).
    T : float
        Time horizon in years.
    n_steps : int
        Number of discrete time steps.
    n_paths : int
        Number of Monte Carlo paths.
    seed : int | None
        Random seed for reproducibility.

    Notes
    -----
    Feller condition for variance to remain positive: 2κθ > ξ²
    The simulation enforces V ≥ 0 via full truncation scheme.
    """

    S0: float
    V0: float
    mu: float
    kappa: float
    theta: float
    xi: float
    rho: float
    T: float
    n_steps: int
    n_paths: int
    seed: int | None = 42

    def __post_init__(self) -> None:
        feller = 2 * self.kappa * self.theta
        xi_sq = self.xi ** 2
        self._feller_satisfied = feller > xi_sq

    @property
    def feller_satisfied(self) -> bool:
        """True if 2κθ > ξ² (variance stays strictly positive a.s.)."""
        return self._feller_satisfied

    def __str__(self) -> str:
        feller_str = "✓" if self.feller_satisfied else "✗ (variance may hit zero)"
        return (
            f"Heston Config\n"
            f"  S0    = {self.S0:.2f}\n"
            f"  V0    = {self.V0:.4f}  (σ0 = {self.V0**0.5:.2%})\n"
            f"  μ     = {self.mu:.4f}\n"
            f"  κ     = {self.kappa:.4f}  (mean-reversion speed)\n"
            f"  θ     = {self.theta:.4f}  (long-run var, σ_∞ = {self.theta**0.5:.2%})\n"
            f"  ξ     = {self.xi:.4f}  (vol-of-vol)\n"
            f"  ρ     = {self.rho:.4f}  (correlation)\n"
            f"  Feller condition 2κθ > ξ²: {feller_str}"
        )


def simulate_heston(
    config: HestonConfig,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Simulate stock price paths under the Heston stochastic volatility model.

    Uses the Euler-Maruyama scheme with full truncation for variance
    (V = max(V, 0) before taking sqrt) to handle the boundary at zero.

    Correlated Brownian motions are generated via Cholesky decomposition:
        W_V = Z1
        W_S = ρ·Z1 + √(1-ρ²)·Z2,   Z1,Z2 ~ i.i.d. N(0,1)

    Parameters
    ----------
    config : HestonConfig
        Heston model parameters.

    Returns
    -------
    times : NDArray[np.float64]
        Time grid of shape (n_steps + 1,).
    paths : NDArray[np.float64]
        Stock price paths of shape (n_paths, n_steps + 1).
    var_paths : NDArray[np.float64]
        Variance paths of shape (n_paths, n_steps + 1).
        Taking sqrt gives instantaneous volatility paths.
    """
    rng = np.random.default_rng(config.seed)

    dt = config.T / config.n_steps
    sqrt_dt = np.sqrt(dt)
    times = np.linspace(0.0, config.T, config.n_steps + 1)

    # Allocate path arrays
    S = np.zeros((config.n_paths, config.n_steps + 1))
    V = np.zeros((config.n_paths, config.n_steps + 1))
    S[:, 0] = config.S0
    V[:, 0] = config.V0

    sqrt_one_minus_rho_sq = np.sqrt(1.0 - config.rho ** 2)

    for t in range(config.n_steps):
        # Two independent standard normals
        Z1 = rng.standard_normal(config.n_paths)
        Z2 = rng.standard_normal(config.n_paths)

        # Correlated shocks
        dW_V = Z1 * sqrt_dt
        dW_S = (config.rho * Z1 + sqrt_one_minus_rho_sq * Z2) * sqrt_dt

        # Current variance — full truncation: use max(V,0) in diffusion
        V_cur = np.maximum(V[:, t], 0.0)
        sqrt_V = np.sqrt(V_cur)

        # Variance update (CIR / mean-reverting)
        V[:, t + 1] = (
            V_cur
            + config.kappa * (config.theta - V_cur) * dt
            + config.xi * sqrt_V * dW_V
        )

        # Stock price update (log-Euler for S to keep it positive)
        S[:, t + 1] = S[:, t] * np.exp(
            (config.mu - 0.5 * V_cur) * dt + sqrt_V * dW_S
        )

    return times, S, V


def heston_path_statistics(
    paths: NDArray[np.float64],
    var_paths: NDArray[np.float64],
) -> dict[str, NDArray[np.float64]]:
    """Compute cross-sectional statistics for Heston price and vol paths.

    Parameters
    ----------
    paths : NDArray[np.float64]
        Price paths of shape (n_paths, n_steps + 1).
    var_paths : NDArray[np.float64]
        Variance paths of shape (n_paths, n_steps + 1).

    Returns
    -------
    dict with keys: mean, p05, p95, p25, p75 for prices,
    and vol_mean, vol_p05, vol_p95 for instantaneous volatility.
    """
    vol_paths = np.sqrt(np.maximum(var_paths, 0.0))
    return {
        "mean":    np.mean(paths, axis=0),
        "p05":     np.percentile(paths, 5, axis=0),
        "p95":     np.percentile(paths, 95, axis=0),
        "p25":     np.percentile(paths, 25, axis=0),
        "p75":     np.percentile(paths, 75, axis=0),
        "vol_mean": np.mean(vol_paths, axis=0),
        "vol_p05":  np.percentile(vol_paths, 5, axis=0),
        "vol_p95":  np.percentile(vol_paths, 95, axis=0),
    }