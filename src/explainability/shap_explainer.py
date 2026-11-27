import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from xgboost import XGBClassifier
from src.models.ml_models import FEATURE_COLS


def run_shap_analysis(
    df: pd.DataFrame,
    model: XGBClassifier,
    out_dir: str = "outputs/plots",
) -> dict:
    """
    Computes SHAP values for the XGBoost model, saves global & local plots,
    and returns structured top feature drivers for the latest trading day.
    """
    os.makedirs(out_dir, exist_ok=True)
    X = df[FEATURE_COLS]

    explainer = shap.TreeExplainer(model)
    shap_explanation = explainer(X)

    # 1. Global Beeswarm Summary Plot
    plt.figure(figsize=(10, 6))
    shap.plots.beeswarm(shap_explanation, show=False)
    plt.title("SHAP Global Feature Impact (XGBoost)")
    plt.tight_layout()
    plt.savefig(f"{out_dir}/shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close()

    # 2. Local Waterfall Plot for the Latest Trading Day
    plt.figure(figsize=(10, 6))
    shap.plots.waterfall(shap_explanation[-1], show=False)
    plt.title(f"SHAP Local Explanation ({df.index[-1].strftime('%Y-%m-%d')})")
    plt.tight_layout()
    plt.savefig(f"{out_dir}/shap_latest_waterfall.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Extract top 5 feature drivers for the latest day
    latest_vals = shap_explanation[-1].values
    latest_feats = X.iloc[-1]
    drivers = sorted(
        zip(FEATURE_COLS, latest_feats.values, latest_vals),
        key=lambda x: abs(x[2]),
        reverse=True,
    )[:5]

    top_drivers = [
        {
            "feature": feat,
            "value": round(float(val), 4),
            "shap_impact": round(float(imp), 4),
            "direction": "Bullish (+)" if imp > 0 else "Bearish (-)",
        }
        for feat, val, imp in drivers
    ]

    latest_prob_up = float(model.predict_proba(X.iloc[[-1]])[0, 1])

    print(f"[INFO] SHAP plots saved in '{out_dir}/'")
    return {
        "latest_date": df.index[-1].strftime("%Y-%m-%d"),
        "latest_close": round(float(df["Close"].iloc[-1]), 2),
        "prob_up_next_day": round(latest_prob_up * 100, 2),
        "top_shap_drivers": top_drivers,
    }
