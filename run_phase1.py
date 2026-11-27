from src.data_pipeline.fetcher import fetch_market_data
from src.data_pipeline.features import engineer_features
from src.stats_math.stat_tests import run_statistical_diagnostics
from src.visualization.eda_plots import generate_eda_plots


def main():
    # Step 1: Fetch Data (Nifty 50: "^NSEI" | US S&P 500: "^GSPC" | Apple: "AAPL")
    raw_df = fetch_market_data(ticker="^NSEI", start_date="2018-01-01", end_date="2026-01-01")

    # Step 2: Engineer Zero-Leakage Features
    feat_df = engineer_features(raw_df)

    # Step 3: Run Statistical Tests
    run_statistical_diagnostics(feat_df)

    # Step 4: Generate Visuals
    generate_eda_plots(feat_df)


if __name__ == "__main__":
    main()
