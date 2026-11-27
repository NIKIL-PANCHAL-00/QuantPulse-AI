import os
import numpy as np
import pandas as pd


def engineer_features(
    df: pd.DataFrame, save_path: str = "data/processed/features.csv"
) -> pd.DataFrame:
    """Creates stationary, zero-leakage technical & statistical features."""
    data = df.copy()

    # 1. Log Returns (Additive & mathematically cleaner than simple returns)
    data["log_return"] = np.log(data["Close"] / data["Close"].shift(1))

    # 2. Rolling Volatility (Annualized 21-day & 63-day)
    data["vol_21d"] = data["log_return"].rolling(window=21).std() * np.sqrt(252)
    data["vol_63d"] = data["log_return"].rolling(window=63).std() * np.sqrt(252)

    # 3. Exponential Moving Averages & Distance Ratio
    data["ema_12"] = data["Close"].ewm(span=12, adjust=False).mean()
    data["ema_26"] = data["Close"].ewm(span=26, adjust=False).mean()
    data["macd"] = data["ema_12"] - data["ema_26"]
    data["ema_ratio"] = (data["Close"] - data["ema_26"]) / data["ema_26"]

    # 4. RSI (14-day) using vectorized NumPy/Pandas
    delta = data["Close"].diff()
    gain = np.where(delta > 0, delta, 0.0)
    loss = np.where(delta < 0, -delta, 0.0)
    avg_gain = pd.Series(gain, index=data.index).rolling(14).mean()
    avg_loss = pd.Series(loss, index=data.index).rolling(14).mean()
    rs = avg_gain / (avg_loss + 1e-10)
    data["rsi_14"] = 100 - (100 / (1 + rs))

    # 5. Bollinger Band Z-Score
    rolling_mean = data["Close"].rolling(20).mean()
    rolling_std = data["Close"].rolling(20).std()
    data["bb_zscore"] = (data["Close"] - rolling_mean) / (rolling_std + 1e-10)

    # 6. Lag Features (Strict past values only)
    for lag in [1, 2, 3, 5]:
        data[f"log_return_lag_{lag}"] = data["log_return"].shift(lag)

    # 7. Target Variable (Next-day direction: 1 if Up, 0 if Down)
    # Shifted -1 so row t predicts t+1 without leaking future data into features
    data["target_next_return"] = data["log_return"].shift(-1)
    data["target_direction"] = (data["target_next_return"] > 0).astype(int)

    data = data.dropna()

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    data.to_csv(save_path)
    print(f"[INFO] Engineered features saved to {save_path} | Shape: {data.shape}")
    return data
