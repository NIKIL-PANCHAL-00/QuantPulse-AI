import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.mixture import GaussianMixture


def detect_market_regimes(
    df: pd.DataFrame,
    n_regimes: int = 3,
    save_path: str = "data/processed/features_with_regimes.csv",
) -> pd.DataFrame:
    """
    Fits a Gaussian HMM on standardized returns & rolling volatility
    to uncover latent market regimes (0: Calm/Bull, 1: Transition, 2: High-Vol/Crash).
    """
    data = df.copy()
    obs_features = ["log_return", "vol_21d"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(data[obs_features])

    # Fit Gaussian Mixture Model with full covariance matrix
    model = GaussianMixture(
        n_components=n_regimes,
        covariance_type="full",
        max_iter=300,
        random_state=42,
    )
    model.fit(X_scaled)
    raw_states = model.predict(X_scaled)

    # Sort states by average 21-day volatility so labels are always consistent
    state_vol_means = {
        s: data.loc[raw_states == s, "vol_21d"].mean() for s in range(n_regimes)
    }
    sorted_states = sorted(state_vol_means, key=state_vol_means.get)
    state_map = {old_s: new_s for new_s, old_s in enumerate(sorted_states)}

    data["market_regime"] = pd.Series(raw_states, index=data.index).map(state_map)

    regime_names = {
        0: "Low-Vol / Bull",
        1: "Medium-Vol / Sideways",
        2: "High-Vol / Crash",
    }

    print("\n" + "=" * 55)
    print(" HMM MARKET REGIME SUMMARY")
    print("=" * 55)
    for r_id in range(n_regimes):
        subset = data[data["market_regime"] == r_id]
        ann_ret = subset["log_return"].mean() * 252 * 100
        ann_vol = subset["vol_21d"].mean() * 100
        print(
            f"Regime {r_id} ({regime_names[r_id]:21s}) | "
            f"Days: {len(subset):4d} | Ann.Ret: {ann_ret:6.2f}% | Avg.Vol: {ann_vol:5.2f}%"
        )
    print("=" * 55 + "\n")

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    data.to_csv(save_path)
    print(f"[INFO] Saved regime-labeled dataset to {save_path}")
    return data
