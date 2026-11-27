import pandas as pd
from src.stats_math.monte_carlo import run_monte_carlo_var
from src.stats_math.hmm_regimes import detect_market_regimes
from src.visualization.phase2_plots import plot_phase2_results


def main():
    # Load Phase 1 output
    df = pd.read_csv("data/processed/features.csv", index_col=0, parse_dates=True)

    # Step 1: Pure NumPy Monte Carlo VaR & CVaR
    mc_results = run_monte_carlo_var(df, n_simulations=10000, horizon_days=30)

    # Step 2: HMM Market Regime Detection
    df_regimes = detect_market_regimes(df, n_regimes=3)

    # Step 3: Save Visualizations
    plot_phase2_results(df_regimes, mc_results)


if __name__ == "__main__":
    main()
