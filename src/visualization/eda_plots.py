import os
import matplotlib.pyplot as plt
import seaborn as sns
import scipy.stats as stats
import plotly.graph_objects as go
import pandas as pd


def generate_eda_plots(df: pd.DataFrame, out_dir: str = "outputs/plots") -> None:
    """Generates static diagnostic plots and an interactive Plotly candlestick chart."""
    os.makedirs(out_dir, exist_ok=True)
    sns.set_theme(style="darkgrid")

    # 1. Returns Distribution + Q-Q Plot (Normality Check)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.histplot(df["log_return"], bins=80, kde=True, ax=axes[0], color="#2E86AB")
    axes[0].set_title("Log Returns Distribution (Fat-Tail Check)")

    stats.probplot(df["log_return"], dist="norm", plot=axes[1])
    axes[1].set_title("Q-Q Plot vs Normal Distribution")

    plt.tight_layout()
    plt.savefig(f"{out_dir}/returns_diagnostics.png", dpi=150)
    plt.close()

    # 2. Feature Correlation Heatmap
    feature_cols = [
        "log_return", "vol_21d", "vol_63d", "macd",
        "ema_ratio", "rsi_14", "bb_zscore"
    ]
    plt.figure(figsize=(9, 7))
    corr = df[feature_cols].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0)
    plt.title("Feature Correlation Matrix")
    plt.tight_layout()
    plt.savefig(f"{out_dir}/correlation_heatmap.png", dpi=150)
    plt.close()

    # 3. Interactive Plotly Candlestick Chart (Last 180 trading days)
    recent = df.tail(180)
    candle = go.Figure(
        data=[
            go.Candlestick(
                x=recent.index,
                open=recent["Open"],
                high=recent["High"],
                low=recent["Low"],
                close=recent["Close"],
                name="Price",
            ),
            go.Scatter(
                x=recent.index,
                y=recent["ema_26"],
                line=dict(color="orange", width=1.5),
                name="EMA 26",
            ),
        ]
    )
    candle.update_layout(
        title="Interactive Market Candlestick & EMA-26 (Last 180 Days)",
        xaxis_rangeslider_visible=False,
        template="plotly_dark",
    )
    candle.write_html(f"{out_dir}/interactive_candlestick.html")
    print(f"[INFO] All EDA plots saved in '{out_dir}/'")
