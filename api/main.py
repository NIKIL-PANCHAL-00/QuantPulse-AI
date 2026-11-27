import os
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from src.stats_math.monte_carlo import run_monte_carlo_var
from src.agent.risk_analyst import REGIME_MAP

app = FastAPI(
    title="QuantPulse AI — Inference API",
    description="Multi-Modal Market Regime, Risk & Anomaly Intelligence Backend",
    version="1.0.0",
)

DATA_PATH = "data/processed/features_ml_ready.csv"
REPORT_PATH = "outputs/reports/executive_risk_report.md"


class RiskTelemetryResponse(BaseModel):
    date: str
    close_price: float
    market_regime: str
    is_anomaly: bool
    vol_21d_pct: float
    rsi_14: float
    var_95_pct: float
    cvar_95_pct: float


@app.get("/health")
def health_check():
    return {"status": "ok", "service": "quantpulse-ai-api"}


@app.get("/telemetry/latest", response_model=RiskTelemetryResponse)
def get_latest_telemetry(horizon_days: int = 30, n_simulations: int = 5000):
    if not os.path.exists(DATA_PATH):
        raise HTTPException(
            status_code=404,
            detail="Processed dataset not found. Run Phases 1–3 first.",
        )

    df = pd.read_csv(DATA_PATH, index_col=0, parse_dates=True)
    latest = df.iloc[-1]
    mc = run_monte_carlo_var(df, n_simulations=n_simulations, horizon_days=horizon_days)

    return RiskTelemetryResponse(
        date=df.index[-1].strftime("%Y-%m-%d"),
        close_price=round(float(latest["Close"]), 2),
        market_regime=REGIME_MAP.get(int(latest["market_regime"]), "Unknown"),
        is_anomaly=bool(latest["is_anomaly"]),
        vol_21d_pct=round(float(latest["vol_21d"]) * 100, 2),
        rsi_14=round(float(latest["rsi_14"]), 2),
        var_95_pct=round(mc["var_95"] * 100, 2),
        cvar_95_pct=round(mc["cvar_95"] * 100, 2),
    )


@app.get("/report")
def get_executive_report():
    if not os.path.exists(REPORT_PATH):
        raise HTTPException(
            status_code=404,
            detail="Executive report not found. Run Phase 5 first.",
        )
    with open(REPORT_PATH, "r", encoding="utf-8") as f:
        return {"report_markdown": f.read()}
