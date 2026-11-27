import os
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


def detect_market_anomalies(
    df: pd.DataFrame,
    contamination: float = 0.03,
    save_path: str = "data/processed/features_ml_ready.csv",
) -> pd.DataFrame:
    """
    Uses Isolation Forest on returns, volatility, and Bollinger Z-score
    to flag structural market anomalies (-1 = Anomaly, 1 = Normal).
    """
    data = df.copy()
    anomaly_features = ["log_return", "vol_21d", "bb_zscore", "rsi_14"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(data[anomaly_features])

    iso_forest = IsolationForest(
        n_estimators=200,
        contamination=contamination,
        random_state=42,
        n_jobs=-1,
    )
    preds = iso_forest.fit_predict(X_scaled)
    scores = iso_forest.decision_function(X_scaled)

    data["is_anomaly"] = (preds == -1).astype(int)
    data["anomaly_score"] = scores

    n_anomalies = int(data["is_anomaly"].sum())
    print("\n" + "=" * 55)
    print(" ISOLATION FOREST ANOMALY REPORT")
    print("=" * 55)
    print(f"Total Trading Days : {len(data)}")
    print(f"Anomalies Detected : {n_anomalies} ({(n_anomalies / len(data)) * 100:.2f}%)")
    print("=" * 55 + "\n")

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    data.to_csv(save_path)
    return data
