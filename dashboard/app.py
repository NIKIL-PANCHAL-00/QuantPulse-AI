import os
import requests
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="QuantPulse AI Dashboard", layout="wide")

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")
DATA_PATH = "data/processed/features_ml_ready.csv"

st.title("QuantPulse AI — Market Regime, Risk & Anomaly Intelligence")

# Sidebar controls
st.sidebar.header("Simulation Controls")
horizon_days = st.sidebar.slider("Monte Carlo Horizon (Days)", 10, 90, 30)
n_sims = st.sidebar.select_slider("Simulations", options=[1000, 5000, 10000], value=5000)

# Fetch live telemetry from FastAPI
try:
    resp = requests.get(
        f"{API_URL}/telemetry/latest",
        params={"horizon_days": horizon_days, "n_simulations": n_sims},
        timeout=15,
    )
    resp.raise_for_status()
    telemetry = resp.json()

    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Latest Close", f"{telemetry['close_price']:,.2f}", telemetry["date"])
    col2.metric("HMM Regime", telemetry["market_regime"])
    col3.metric("Anomaly Alert", "ALERT" if telemetry["is_anomaly"] else "Normal")
    col4.metric(f"{horizon_days}D 95% VaR", f"{telemetry['var_95_pct']}%")
    col5.metric(f"{horizon_days}D 95% CVaR", f"{telemetry['cvar_95_pct']}%")
except Exception as e:
    st.error(f"Could not connect to FastAPI backend at {API_URL}: {e}")

st.divider()

# Tabs for Charts, Explainability & GenAI Report
tab1, tab2, tab3 = st.tabs(["Market & Anomalies", "SHAP & Risk Plots", "GenAI Risk Report"])

with tab1:
    if os.path.exists(DATA_PATH):
        df = pd.read_csv(DATA_PATH, index_col=0, parse_dates=True).tail(180)
        anomalies = df[df["is_anomaly"] == 1]

        fig = go.Figure(
            data=[
                go.Candlestick(
                    x=df.index,
                    open=df["Open"],
                    high=df["High"],
                    low=df["Low"],
                    close=df["Close"],
                    name="Price",
                ),
                go.Scatter(
                    x=anomalies.index,
                    y=anomalies["Close"],
                    mode="markers",
                    marker=dict(color="red", size=10, symbol="x"),
                    name="Detected Anomaly",
                ),
            ]
        )
        fig.update_layout(
            title="Last 180 Trading Days — Price & Isolation Forest Anomalies",
            xaxis_rangeslider_visible=False,
            template="plotly_dark",
            height=500,
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("Processed data not found. Run Phases 1–3 first.")

with tab2:
    c1, c2 = st.columns(2)
    plots = [
        ("outputs/plots/hmm_market_regimes.png", "HMM Market Regimes"),
        ("outputs/plots/monte_carlo_var.png", "Monte Carlo VaR Distribution"),
        ("outputs/plots/shap_summary.png", "SHAP Global Feature Impact"),
        ("outputs/plots/shap_latest_waterfall.png", "SHAP Latest Day Explanation"),
    ]
    for idx, (path, caption) in enumerate(plots):
        target_col = c1 if idx % 2 == 0 else c2
        if os.path.exists(path):
            target_col.image(path, caption=caption, use_container_width=True)

with tab3:
    try:
        r = requests.get(f"{API_URL}/report", timeout=10)
        if r.status_code == 200:
            st.markdown(r.json()["report_markdown"])
        else:
            st.info("Executive report not generated yet. Run `python run_phase5.py`.")
    except Exception:
        st.info("Start the FastAPI server to load the Executive Risk Report.")
