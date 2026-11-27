import pandas as pd
from src.models.anomaly_detector import detect_market_anomalies
from src.models.ml_models import train_xgboost_walk_forward
from src.visualization.phase3_plots import plot_phase3_results


def main():
    # Load Phase 2 output
    df = pd.read_csv(
        "data/processed/features_with_regimes.csv", index_col=0, parse_dates=True
    )

    # Step 1: Unsupervised Anomaly Detection
    df_ml = detect_market_anomalies(df, contamination=0.03)

    # Step 2: Walk-Forward XGBoost + MLflow Logging
    final_model, metrics = train_xgboost_walk_forward(df_ml, n_splits=5)

    # Step 3: Save Plots
    plot_phase3_results(df_ml, final_model)


if __name__ == "__main__":
    main()
