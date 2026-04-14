"""
GBM Stock Price Simulator — CLI entry point.

Usage
-----
  python main.py                          # Run with defaults (AAPL)
  python main.py --ticker MSFT            # Fetch MSFT params from Yahoo Finance
  python main.py --ticker SPY --period 5y # Use 5 years of history
  python main.py --no-fetch               # Use manually specified μ, σ, S0

Run `python main.py --help` for the full option list.
"""

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # non-interactive backend — figures saved to disk

# Add project root to path so `src` is importable regardless of cwd
sys.path.insert(0, str(Path(__file__).parent))

from src.gbm import GBMConfig, simulate_gbm, final_prices, path_statistics
from src.estimator import estimate_parameters, EstimatedParams
from src.black_scholes import OptionSpec, price_option, price_over_spot
from src.analytics import summarize_simulation
from src.visualizer import (
    plot_price_paths,
    plot_return_distribution,
    plot_option_payoff,
    plot_greeks_vs_spot,
)


# ---------------------------------------------------------------------------
# Default simulation config — override via CLI flags
# ---------------------------------------------------------------------------
DEFAULTS: dict = {
    "ticker": "AAPL",
    "period": "2y",
    "n_paths": 1000,
    "n_steps": 252,
    "T": 1.0,
    "seed": 42,
    # Manual overrides (used only with --no-fetch)
    "mu": 0.10,
    "sigma": 0.25,
    "S0": 100.0,
    # Black-Scholes defaults
    "strike_offset": 0.0,   # K = S0 * (1 + offset), e.g. 0.05 → 5% OTM
    "r": 0.045,
    "bs_T": 0.5,
    "option_type": "call",
    # Output
    "output_dir": "output",
}


def parse_args() -> argparse.Namespace:
    """Build and parse the CLI argument parser."""
    p = argparse.ArgumentParser(
        prog="gbm_simulator",
        description="Geometric Brownian Motion stock price simulator with Black-Scholes pricer.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Data source
    p.add_argument("--ticker", default=DEFAULTS["ticker"],
                   help="Yahoo Finance ticker for parameter estimation.")
    p.add_argument("--period", default=DEFAULTS["period"],
                   help="Historical period for yfinance (e.g. 1y, 2y, 5y).")
    p.add_argument("--no-fetch", action="store_true",
                   help="Skip yfinance; use --mu, --sigma, --S0 directly.")
    p.add_argument("--mu", type=float, default=DEFAULTS["mu"],
                   help="Manual annualized drift (used with --no-fetch).")
    p.add_argument("--sigma", type=float, default=DEFAULTS["sigma"],
                   help="Manual annualized volatility (used with --no-fetch).")
    p.add_argument("--S0", type=float, default=DEFAULTS["S0"],
                   help="Manual initial price (used with --no-fetch).")

    # Simulation
    p.add_argument("--n-paths", type=int, default=DEFAULTS["n_paths"],
                   help="Number of Monte Carlo paths.")
    p.add_argument("--n-steps", type=int, default=DEFAULTS["n_steps"],
                   help="Number of time steps (252 ≈ daily for 1 year).")
    p.add_argument("--T", type=float, default=DEFAULTS["T"],
                   help="Simulation horizon in years.")
    p.add_argument("--seed", type=int, default=DEFAULTS["seed"],
                   help="Random seed (use -1 for non-deterministic).")

    # Black-Scholes
    p.add_argument("--strike-offset", type=float, default=DEFAULTS["strike_offset"],
                   help="Strike as fraction offset from S0 (0.0 = ATM, 0.05 = 5%% OTM call).")
    p.add_argument("--r", type=float, default=DEFAULTS["r"],
                   help="Risk-free rate for Black-Scholes.")
    p.add_argument("--bs-T", type=float, default=DEFAULTS["bs_T"],
                   help="Time to expiry for Black-Scholes (years).")
    p.add_argument("--option-type", choices=["call", "put"], default=DEFAULTS["option_type"],
                   help="European option type.")

    # Output
    p.add_argument("--output-dir", default=DEFAULTS["output_dir"],
                   help="Directory to save figures.")
    p.add_argument("--quiet", action="store_true",
                   help="Suppress printed output.")

    return p.parse_args()


def run(args: argparse.Namespace) -> None:
    """Execute the full simulation + pricing pipeline."""
    output_dir = Path(args.output_dir)
    log = (lambda *a, **kw: None) if args.quiet else print

    # ------------------------------------------------------------------
    # 1. Parameter estimation
    # ------------------------------------------------------------------
    log("\n" + "=" * 60)
    log("  GBM STOCK PRICE SIMULATOR")
    log("=" * 60)

    if args.no_fetch:
        log(f"\n[1/4] Using manual parameters: μ={args.mu:.2%}  σ={args.sigma:.2%}  S0={args.S0:.2f}")
        params = EstimatedParams(
            ticker="MANUAL",
            mu=args.mu,
            sigma=args.sigma,
            S0=args.S0,
            n_obs=0,
            period="N/A",
            daily_mean=args.mu / 252,
            daily_std=args.sigma / (252 ** 0.5),
        )
        log_returns_hist = None
    else:
        log(f"\n[1/4] Fetching historical data for {args.ticker} ({args.period})...")
        try:
            params, log_returns_hist = estimate_parameters(args.ticker, args.period)
        except Exception as exc:
            print(f"ERROR: Could not fetch data — {exc}")
            print("Tip: try --no-fetch to use manual parameters instead.")
            sys.exit(1)

    log(f"\n{params}")

    # ------------------------------------------------------------------
    # 2. GBM simulation
    # ------------------------------------------------------------------
    seed = None if args.seed == -1 else args.seed
    config = GBMConfig(
        S0=params.S0,
        mu=params.mu,
        sigma=params.sigma,
        T=args.T,
        n_steps=args.n_steps,
        n_paths=args.n_paths,
        seed=seed,
    )

    log(f"\n[2/4] Simulating {config.n_paths:,} GBM paths over T={config.T:.1f} year(s) "
        f"({config.n_steps} steps)...")
    times, paths = simulate_gbm(config)
    terminal = final_prices(paths)
    stats = path_statistics(paths)
    summary = summarize_simulation(terminal, params.S0, config.T)

    log(f"\n  Simulation summary:")
    log(str(summary))

    # ------------------------------------------------------------------
    # 3. Black-Scholes pricing
    # ------------------------------------------------------------------
    K = params.S0 * (1.0 + args.strike_offset)
    spec = OptionSpec(
        S=params.S0,
        K=K,
        r=args.r,
        sigma=params.sigma,
        T=args.bs_T,
        option_type=args.option_type,
    )
    result = price_option(spec)

    log(f"\n[3/4] Black-Scholes {spec.option_type.upper()}  "
        f"S={spec.S:.2f}  K={spec.K:.2f}  T={spec.T:.2f}y  σ={spec.sigma:.2%}")
    log(str(result))

    spots, bs_prices, intrinsic = price_over_spot(spec)

    # ------------------------------------------------------------------
    # 4. Visualizations
    # ------------------------------------------------------------------
    log(f"\n[4/4] Generating figures → {output_dir}/")

    plot_price_paths(times, paths, stats, config, summary, output_dir=output_dir)
    log("  ✓ price_paths.png")

    if log_returns_hist is not None:
        plot_return_distribution(log_returns_hist, terminal, params, summary,
                                 output_dir=output_dir)
        log("  ✓ return_distribution.png")

    plot_option_payoff(spec, spots, bs_prices, intrinsic, result, output_dir=output_dir)
    log(f"  ✓ option_payoff_{spec.option_type}.png")

    plot_greeks_vs_spot(spec, spots, output_dir=output_dir)
    log(f"  ✓ greeks_{spec.option_type}.png")

    log(f"\nDone. All figures saved to '{output_dir}/'.")
    log("=" * 60 + "\n")


def main() -> None:
    args = parse_args()
    run(args)


if __name__ == "__main__":
    main()
