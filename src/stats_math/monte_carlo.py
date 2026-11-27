import numpy as np
import pandas as pd


def run_monte_carlo_var(
    df: pd.DataFrame,
    n_simulations: int = 10000,
    horizon_days: int = 30,
    seed: int = 42,
) -> dict:
    """
    Pure NumPy vectorized Geometric Brownian Motion (GBM) simulation.
    Computes 95% and 99% Value at Risk (VaR) and Conditional VaR (CVaR).
    """
    rng = np.random.default_rng(seed)

    log_returns = df["log_return"].dropna().to_numpy()
    last_price = float(df["Close"].iloc[-1])

    # Daily drift (mu) and volatility (sigma)
    mu = np.mean(log_returns)
    sigma = np.std(log_returns, ddof=1)
    drift = mu - 0.5 * (sigma ** 2)

    # Vectorized standard normal shocks: shape (horizon_days, n_simulations)
    Z = rng.standard_normal((horizon_days, n_simulations))
    daily_log_shocks = drift + sigma * Z

    # Cumulative log returns & simulated price paths
    cum_log_returns = np.cumsum(daily_log_shocks, axis=0)
    price_paths = last_price * np.exp(cum_log_returns)

    # Prepend initial price at t=0
    start_row = np.full((1, n_simulations), last_price)
    price_paths = np.vstack([start_row, price_paths])

    # Terminal percentage returns at end of horizon
    terminal_returns = (price_paths[-1] - last_price) / last_price

    # VaR & CVaR (Expected Shortfall)
    var_95 = float(np.percentile(terminal_returns, 5))
    cvar_95 = float(terminal_returns[terminal_returns <= var_95].mean())

    var_99 = float(np.percentile(terminal_returns, 1))
    cvar_99 = float(terminal_returns[terminal_returns <= var_99].mean())

    print("\n" + "=" * 55)
    print(f" MONTE CARLO RISK REPORT ({n_simulations:,} paths | {horizon_days} days)")
    print("=" * 55)
    print(f"Current Price        : {last_price:,.2f}")
    print(f"Expected Median Price: {np.median(price_paths[-1]):,.2f}")
    print(f"95% VaR  (Max Loss)  : {var_95 * 100:.2f}%")
    print(f"95% CVaR (Tail Risk) : {cvar_95 * 100:.2f}%")
    print(f"99% VaR  (Max Loss)  : {var_99 * 100:.2f}%")
    print(f"99% CVaR (Tail Risk) : {cvar_99 * 100:.2f}%")
    print("=" * 55 + "\n")

    return {
        "price_paths": price_paths,
        "terminal_returns": terminal_returns,
        "var_95": var_95,
        "cvar_95": cvar_95,
        "var_99": var_99,
        "cvar_99": cvar_99,
    }
