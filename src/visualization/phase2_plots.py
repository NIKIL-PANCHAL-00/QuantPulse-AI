import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_phase2_results(
    df_regimes: pd.DataFrame,
    mc_results: dict,
    out_dir: str = "outputs/plots",
) -> None:
    """Saves Monte Carlo simulation fan chart + HMM Regime price overlay."""
    os.makedirs(out_dir, exist_ok=True)

    # 1. Monte Carlo Paths + Terminal Return Distribution
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))

    paths = mc_results["price_paths"]
    axes[0].plot(paths[:, :100], alpha=0.15, color="#1f77b4")
    axes[0].plot(np.median(paths, axis=1), color="red", linewidth=2, label="Median Path")
    axes[0].set_title("Monte Carlo Simulation (100 Sample Paths)")
    axes[0].set_xlabel("Trading Days Ahead")
    axes[0].set_ylabel("Simulated Price")
    axes[0].legend()

    term_ret = mc_results["terminal_returns"] * 100
    axes[1].hist(term_ret, bins=70, color="#2E86AB", alpha=0.75, edgecolor="black")
    axes[1].axvline(mc_results["var_95"] * 100, color="orange", linestyle="--", linewidth=2, label="95% VaR")
    axes[1].axvline(mc_results["cvar_95"] * 100, color="red", linestyle="-", linewidth=2, label="95% CVaR")
    axes[1].set_title("30-Day Simulated Return Distribution")
    axes[1].set_xlabel("Return (%)")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(f"{out_dir}/monte_carlo_var.png", dpi=150)
    plt.close()

    # 2. HMM Market Regimes Over Price Chart
    plt.figure(figsize=(14, 6))
    colors = {0: "#2ecc71", 1: "#f39c12", 2: "#e74c3c"}
    labels = {0: "Low-Vol / Bull", 1: "Medium-Vol / Sideways", 2: "High-Vol / Crash"}

    plt.plot(df_regimes.index, df_regimes["Close"], color="gray", alpha=0.4, linewidth=1)
    for regime_id in [0, 1, 2]:
        mask = df_regimes["market_regime"] == regime_id
        plt.scatter(
            df_regimes.index[mask],
            df_regimes.loc[mask, "Close"],
            c=colors[regime_id],
            label=labels[regime_id],
            s=10,
            alpha=0.8,
        )

    plt.title("HMM Detected Market Regimes")
    plt.xlabel("Date")
    plt.ylabel("Close Price")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{out_dir}/hmm_market_regimes.png", dpi=150)
    plt.close()

    print(f"[INFO] Phase 2 plots saved in '{out_dir}/'")
