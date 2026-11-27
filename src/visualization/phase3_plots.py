import os
import matplotlib.pyplot as plt
import pandas as pd
from xgboost import XGBClassifier
from src.models.ml_models import FEATURE_COLS


def plot_phase3_results(
    df: pd.DataFrame,
    model: XGBClassifier,
    out_dir: str = "outputs/plots",
) -> None:
    """Saves Anomaly Overlay Chart and XGBoost Feature Importance plot."""
    os.makedirs(out_dir, exist_ok=True)

    # 1. Price Chart with Isolation Forest Anomalies
    plt.figure(figsize=(14, 6))
    plt.plot(df.index, df["Close"], color="#2E86AB", linewidth=1.2, label="Close Price")
    anomalies = df[df["is_anomaly"] == 1]
    plt.scatter(
        anomalies.index,
        anomalies["Close"],
        color="red",
        s=30,
        zorder=5,
        label="Detected Anomaly",
    )
    plt.title("Isolation Forest Detected Market Anomalies")
    plt.xlabel("Date")
    plt.ylabel("Close Price")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{out_dir}/isolation_forest_anomalies.png", dpi=150)
    plt.close()

    # 2. XGBoost Feature Importance
    importances = pd.Series(model.feature_importances_, index=FEATURE_COLS).sort_values()
    plt.figure(figsize=(10, 6))
    importances.plot(kind="barh", color="#1abc9c")
    plt.title("XGBoost Feature Importance (Walk-Forward Baseline)")
    plt.xlabel("Importance Score")
    plt.tight_layout()
    plt.savefig(f"{out_dir}/xgboost_feature_importance.png", dpi=150)
    plt.close()

    print(f"[INFO] Phase 3 plots saved in '{out_dir}/'")
