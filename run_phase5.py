import pandas as pd
from src.stats_math.monte_carlo import run_monte_carlo_var
from src.models.ml_models import train_xgboost_walk_forward
from src.explainability.shap_explainer import run_shap_analysis
from src.agent.risk_analyst import generate_risk_report, REGIME_MAP


def main():
    # Load Phase 3 output
    df = pd.read_csv("data/processed/features_ml_ready.csv", index_col=0, parse_dates=True)

    # Step 1: Get latest Monte Carlo risk metrics
    mc = run_monte_carlo_var(df, n_simulations=10000, horizon_days=30)

    # Step 2: Fit XGBoost model & run SHAP Explainability
    xgb_model, _ = train_xgboost_walk_forward(df, n_splits=5)
    shap_summary = run_shap_analysis(df, xgb_model)

    # Step 3: Build unified telemetry context for the GenAI Agent
    latest_row = df.iloc[-1]
    context = {
        **shap_summary,
        "market_regime": REGIME_MAP.get(int(latest_row["market_regime"]), "Unknown"),
        "is_anomaly": bool(latest_row["is_anomaly"]),
        "vol_21d_pct": round(float(latest_row["vol_21d"]) * 100, 2),
        "var_95_pct": round(mc["var_95"] * 100, 2),
        "cvar_95_pct": round(mc["cvar_95"] * 100, 2),
    }

    # Step 4: Generate Executive Risk Report via Gemini Agent
    report = generate_risk_report(context)
    print("\n" + "=" * 60)
    print(report)
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
