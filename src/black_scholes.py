"""
Black-Scholes European options pricing and Greeks.

Implements closed-form pricing for European calls and puts under the
Black-Scholes model, along with the full set of first- and second-order
Greeks (Delta, Gamma, Vega, Theta, Rho).

All Greeks are expressed in standard market conventions:
  - Theta: per calendar day (divide by 365)
  - Vega:  per 1-point move in vol (divide by 100 for 1% move)
  - Rho:   per 1-point move in rate (divide by 100 for 1% move)
"""

from dataclasses import dataclass
import numpy as np
from numpy.typing import NDArray
from scipy.stats import norm


@dataclass
class OptionSpec:
    """Specification for a European option.

    Parameters
    ----------
    S : float
        Current underlying price.
    K : float
        Strike price.
    r : float
        Risk-free interest rate (annualized, continuously compounded).
    sigma : float
        Implied / model volatility (annualized).
    T : float
        Time to expiration in years.
    option_type : str
        ``"call"`` or ``"put"``.
    q : float, optional
        Continuous dividend yield (default 0.0).
    """

    S: float
    K: float
    r: float
    sigma: float
    T: float
    option_type: str = "call"
    q: float = 0.0

    def __post_init__(self) -> None:
        if self.option_type not in ("call", "put"):
            raise ValueError(f"option_type must be 'call' or 'put', got '{self.option_type}'")
        if self.T <= 0:
            raise ValueError(f"Time to expiry T must be positive, got {self.T}")
        if self.sigma <= 0:
            raise ValueError(f"Volatility sigma must be positive, got {self.sigma}")
        if self.S <= 0 or self.K <= 0:
            raise ValueError("S and K must be positive")


@dataclass
class BSResult:
    """Black-Scholes pricing and Greeks for a single option.

    Parameters
    ----------
    price : float
        Option fair value.
    delta : float
        ∂V/∂S — sensitivity to underlying price.
    gamma : float
        ∂²V/∂S² — rate of change of delta.
    vega : float
        ∂V/∂σ (per 1-vol-point, i.e., divided by 100).
    theta : float
        ∂V/∂t (per calendar day, i.e., divided by 365).
    rho : float
        ∂V/∂r (per 1-rate-point, i.e., divided by 100).
    d1 : float
        Intermediate d1 value (for diagnostics).
    d2 : float
        Intermediate d2 value (for diagnostics).
    """

    price: float
    delta: float
    gamma: float
    vega: float
    theta: float
    rho: float
    d1: float
    d2: float

    def __str__(self) -> str:
        return (
            f"  Price : {self.price:>10.4f}\n"
            f"  Delta : {self.delta:>10.4f}\n"
            f"  Gamma : {self.gamma:>10.4f}\n"
            f"  Vega  : {self.vega:>10.4f}  (per 1-vol-point)\n"
            f"  Theta : {self.theta:>10.4f}  (per calendar day)\n"
            f"  Rho   : {self.rho:>10.4f}  (per 1-rate-point)"
        )


def _d1_d2(S: float, K: float, r: float, sigma: float, T: float, q: float) -> tuple[float, float]:
    """Compute Black-Scholes d1 and d2.

    Parameters
    ----------
    S, K, r, sigma, T, q : float
        Standard BS model inputs (see :class:`OptionSpec`).

    Returns
    -------
    d1, d2 : tuple[float, float]
    """
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return float(d1), float(d2)


def price_option(spec: OptionSpec) -> BSResult:
    """Price a European option and compute all Greeks via Black-Scholes.

    Supports continuous dividend yield q (Merton extension).

    Parameters
    ----------
    spec : OptionSpec
        Option specification.

    Returns
    -------
    BSResult
        Option price and all first/second-order Greeks.

    Notes
    -----
    Greeks conventions used here:
      - Vega  = ∂V/∂σ / 100  (change per 1-percentage-point vol move)
      - Theta = ∂V/∂t / 365  (change per calendar day)
      - Rho   = ∂V/∂r / 100  (change per 1-percentage-point rate move)
    """
    S, K, r, sigma, T, q = spec.S, spec.K, spec.r, spec.sigma, spec.T, spec.q
    d1, d2 = _d1_d2(S, K, r, sigma, T, q)

    sqrt_T = np.sqrt(T)
    exp_qT = np.exp(-q * T)
    exp_rT = np.exp(-r * T)

    N_d1 = norm.cdf(d1)
    N_d2 = norm.cdf(d2)
    n_d1 = norm.pdf(d1)  # standard normal PDF — appears in Gamma and Vega

    if spec.option_type == "call":
        price = S * exp_qT * N_d1 - K * exp_rT * N_d2
        delta = exp_qT * N_d1
        theta = (
            -(S * exp_qT * n_d1 * sigma) / (2 * sqrt_T)
            - r * K * exp_rT * N_d2
            + q * S * exp_qT * N_d1
        ) / 365.0
        rho = K * T * exp_rT * N_d2 / 100.0
    else:  # put
        N_neg_d1 = norm.cdf(-d1)
        N_neg_d2 = norm.cdf(-d2)
        price = K * exp_rT * N_neg_d2 - S * exp_qT * N_neg_d1
        delta = -exp_qT * N_neg_d1
        theta = (
            -(S * exp_qT * n_d1 * sigma) / (2 * sqrt_T)
            + r * K * exp_rT * N_neg_d2
            - q * S * exp_qT * N_neg_d1
        ) / 365.0
        rho = -K * T * exp_rT * N_neg_d2 / 100.0

    # Gamma and Vega are identical for calls and puts
    gamma = (exp_qT * n_d1) / (S * sigma * sqrt_T)
    vega = S * exp_qT * n_d1 * sqrt_T / 100.0

    return BSResult(
        price=float(price),
        delta=float(delta),
        gamma=float(gamma),
        vega=float(vega),
        theta=float(theta),
        rho=float(rho),
        d1=d1,
        d2=d2,
    )


def price_over_spot(
    spec: OptionSpec,
    spot_range: NDArray[np.float64] | None = None,
    n_points: int = 200,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Compute option price and intrinsic (payoff) value over a range of spots.

    Useful for generating the hockey-stick + BS curve diagram.

    Parameters
    ----------
    spec : OptionSpec
        Option specification. The ``S`` field is ignored — replaced by
        the sweep values.
    spot_range : NDArray[np.float64] | None, optional
        Custom spot prices to evaluate. If None, defaults to
        [0.5K, 1.5K] with ``n_points`` steps.
    n_points : int, optional
        Number of spot points when ``spot_range`` is None (default 200).

    Returns
    -------
    spots : NDArray[np.float64]
        Spot prices evaluated.
    bs_prices : NDArray[np.float64]
        Black-Scholes option value at each spot.
    intrinsic : NDArray[np.float64]
        Intrinsic (payoff) value at each spot (max(S-K,0) or max(K-S,0)).
    """
    if spot_range is None:
        spot_range = np.linspace(0.5 * spec.K, 1.5 * spec.K, n_points)

    bs_prices = np.array(
        [
            price_option(
                OptionSpec(
                    S=float(s),
                    K=spec.K,
                    r=spec.r,
                    sigma=spec.sigma,
                    T=spec.T,
                    option_type=spec.option_type,
                    q=spec.q,
                )
            ).price
            for s in spot_range
        ]
    )

    if spec.option_type == "call":
        intrinsic = np.maximum(spot_range - spec.K, 0.0)
    else:
        intrinsic = np.maximum(spec.K - spot_range, 0.0)

    return spot_range, bs_prices, intrinsic


def implied_volatility(
    market_price: float,
    spec: OptionSpec,
    tol: float = 1e-6,
    max_iter: int = 200,
) -> float:
    """Compute implied volatility via Newton-Raphson iteration.

    Parameters
    ----------
    market_price : float
        Observed market price of the option.
    spec : OptionSpec
        Option specification. The ``sigma`` field is used as the initial guess.
    tol : float, optional
        Convergence tolerance (default 1e-6).
    max_iter : int, optional
        Maximum number of Newton iterations (default 200).

    Returns
    -------
    float
        Implied volatility (annualized). Returns NaN if non-convergent.
    """
    sigma = spec.sigma  # initial guess
    for _ in range(max_iter):
        trial = OptionSpec(
            S=spec.S, K=spec.K, r=spec.r, sigma=sigma,
            T=spec.T, option_type=spec.option_type, q=spec.q
        )
        result = price_option(trial)
        diff = result.price - market_price
        if abs(diff) < tol:
            return sigma
        # Vega in raw units (not divided by 100)
        vega_raw = result.vega * 100.0
        if abs(vega_raw) < 1e-10:
            break
        sigma -= diff / vega_raw
        if sigma <= 0:
            sigma = 1e-6

    return float("nan")
