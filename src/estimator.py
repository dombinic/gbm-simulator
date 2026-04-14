"""
Parameter estimation for GBM from historical price data.

Estimates annualized drift (μ) and volatility (σ) from log returns,
as these are the sufficient statistics under the GBM model.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray

try:
    import yfinance as yf
    YFINANCE_AVAILABLE = True
except ImportError:
    YFINANCE_AVAILABLE = False

# Trading days per year — standard convention in equity markets
TRADING_DAYS_PER_YEAR: int = 252


@dataclass
class EstimatedParams:
    """Estimated GBM parameters from historical data.

    Parameters
    ----------
    ticker : str
        The equity ticker used for estimation.
    mu : float
        Annualized drift estimated from log returns.
    sigma : float
        Annualized volatility estimated from log returns.
    S0 : float
        Most recent closing price (natural choice for simulation start).
    n_obs : int
        Number of log-return observations used.
    period : str
        The historical period fetched (e.g., "1y", "2y").
    daily_mean : float
        Raw daily mean of log returns (before annualizing).
    daily_std : float
        Raw daily std dev of log returns (before annualizing).
    """

    ticker: str
    mu: float
    sigma: float
    S0: float
    n_obs: int
    period: str
    daily_mean: float
    daily_std: float

    def __str__(self) -> str:
        return (
            f"Estimated GBM parameters for {self.ticker}\n"
            f"  S0    = {self.S0:.2f}\n"
            f"  μ     = {self.mu:.4f}  ({self.mu * 100:.2f}% annualized drift)\n"
            f"  σ     = {self.sigma:.4f}  ({self.sigma * 100:.2f}% annualized vol)\n"
            f"  n_obs = {self.n_obs} daily returns over period '{self.period}'"
        )


def fetch_prices(ticker: str, period: str = "2y") -> pd.Series:
    """Download adjusted closing prices from Yahoo Finance.

    Parameters
    ----------
    ticker : str
        Stock ticker symbol (e.g., ``"AAPL"``, ``"SPY"``).
    period : str, optional
        Historical look-back period accepted by yfinance
        (e.g., ``"1y"``, ``"2y"``, ``"5y"``). Default is ``"2y"``.

    Returns
    -------
    pd.Series
        Adjusted closing prices indexed by date, sorted ascending.

    Raises
    ------
    ImportError
        If yfinance is not installed.
    ValueError
        If no price data is returned for the given ticker/period.
    """
    if not YFINANCE_AVAILABLE:
        raise ImportError(
            "yfinance is required for live data fetching. "
            "Install it with: pip install yfinance"
        )

    raw = yf.download(ticker, period=period, auto_adjust=True, progress=False)

    if raw.empty:
        raise ValueError(
            f"No price data returned for ticker '{ticker}' over period '{period}'. "
            "Check the ticker symbol and your internet connection."
        )

    prices: pd.Series = raw["Close"].squeeze().dropna().sort_index()
    return prices


def compute_log_returns(prices: pd.Series) -> NDArray[np.float64]:
    """Compute daily log returns from a price series.

    Log returns are preferred over simple returns for GBM estimation
    because they are additive and normally distributed under GBM.

    Parameters
    ----------
    prices : pd.Series
        Price series (any frequency, but typically daily closes).

    Returns
    -------
    NDArray[np.float64]
        Array of log returns r_i = ln(S_i / S_{i-1}).
    """
    log_returns: NDArray[np.float64] = np.diff(np.log(prices.values))
    return log_returns


def estimate_parameters(
    ticker: str,
    period: str = "2y",
    trading_days: int = TRADING_DAYS_PER_YEAR,
) -> tuple[EstimatedParams, NDArray[np.float64]]:
    """Estimate GBM drift and volatility from historical Yahoo Finance data.

    The estimation procedure:
    1. Download adjusted close prices via yfinance.
    2. Compute daily log returns: r_i = ln(S_i / S_{i-1}).
    3. Estimate daily mean (m) and daily std dev (s) of log returns.
    4. Annualize: σ = s * √(trading_days), μ = m * trading_days + σ²/2.

    The μ adjustment (+σ²/2) converts from the log-return mean (which
    estimates μ - σ²/2 under GBM) back to the true drift parameter μ.

    Parameters
    ----------
    ticker : str
        Stock ticker symbol.
    period : str, optional
        Historical look-back period (default ``"2y"``).
    trading_days : int, optional
        Number of trading days per year for annualization (default 252).

    Returns
    -------
    params : EstimatedParams
        Dataclass containing μ, σ, S0, and metadata.
    log_returns : NDArray[np.float64]
        Raw daily log returns used for estimation (useful for plotting).

    Examples
    --------
    >>> params, returns = estimate_parameters("AAPL", period="1y")
    >>> print(params)
    """
    prices = fetch_prices(ticker, period)
    log_returns = compute_log_returns(prices)

    daily_mean: float = float(np.mean(log_returns))
    daily_std: float = float(np.std(log_returns, ddof=1))  # unbiased estimator

    # Annualize
    sigma: float = daily_std * np.sqrt(trading_days)
    # Recover true drift from log-return mean: E[r_i] = (μ - σ²/2) * dt
    mu: float = daily_mean * trading_days + 0.5 * sigma**2

    S0: float = float(prices.iloc[-1])

    params = EstimatedParams(
        ticker=ticker,
        mu=mu,
        sigma=sigma,
        S0=S0,
        n_obs=len(log_returns),
        period=period,
        daily_mean=daily_mean,
        daily_std=daily_std,
    )

    return params, log_returns


def estimate_from_prices(
    prices: NDArray[np.float64] | pd.Series,
    ticker: str = "CUSTOM",
    trading_days: int = TRADING_DAYS_PER_YEAR,
) -> tuple[EstimatedParams, NDArray[np.float64]]:
    """Estimate GBM parameters from a user-supplied price array.

    Useful when you already have prices and don't want to fetch from Yahoo.

    Parameters
    ----------
    prices : array-like
        Sequence of prices (daily closes or any consistent frequency).
    ticker : str, optional
        Label for the asset (default ``"CUSTOM"``).
    trading_days : int, optional
        Trading days per year for annualization (default 252).

    Returns
    -------
    params : EstimatedParams
        Estimated GBM parameters.
    log_returns : NDArray[np.float64]
        Daily log returns.
    """
    if isinstance(prices, pd.Series):
        price_array = prices.values.astype(np.float64)
    else:
        price_array = np.asarray(prices, dtype=np.float64)

    log_returns = np.diff(np.log(price_array))

    daily_mean = float(np.mean(log_returns))
    daily_std = float(np.std(log_returns, ddof=1))

    sigma = daily_std * np.sqrt(trading_days)
    mu = daily_mean * trading_days + 0.5 * sigma**2

    params = EstimatedParams(
        ticker=ticker,
        mu=mu,
        sigma=sigma,
        S0=float(price_array[-1]),
        n_obs=len(log_returns),
        period="custom",
        daily_mean=daily_mean,
        daily_std=daily_std,
    )

    return params, log_returns
