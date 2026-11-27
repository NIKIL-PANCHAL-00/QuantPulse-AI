import os
import pandas as pd
import yfinance as yf


def fetch_market_data(
    ticker: str = "^NSEI",
    start_date: str = "2018-01-01",
    end_date: str = "2026-01-01",
    save_path: str = "data/raw/market_data.csv",
) -> pd.DataFrame:
    """Downloads OHLCV market data and flattens MultiIndex columns."""
    print(f"[INFO] Fetching data for {ticker} ({start_date} to {end_date})...")
    df = yf.download(ticker, start=start_date, end=end_date, progress=False)

    if df.empty:
        raise ValueError(f"No data fetched for ticker: {ticker}")

    # Handle yfinance MultiIndex columns safely
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df.index = pd.to_datetime(df.index)
    df = df.sort_index()
    df = df.ffill().dropna()

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    df.to_csv(save_path)
    print(f"[INFO] Saved raw data to {save_path} | Shape: {df.shape}")
    return df
