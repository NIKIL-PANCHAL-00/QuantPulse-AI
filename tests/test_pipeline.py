import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from src.stats_math.monte_carlo import run_monte_carlo_var
from api.main import app


def test_monte_carlo_var_properties():
    """Verify CVaR is always <= VaR and simulations match requested shape."""
    dates = pd.date_range("2023-01-01", periods=100, freq="B")
    rng = np.random.default_rng(0)
    prices = 100 * np.exp(np.cumsum(rng.normal(0.0005, 0.015, size=100)))
    df = pd.DataFrame({"Close": prices}, index=dates)
    df["log_return"] = np.log(df["Close"] / df["Close"].shift(1))

    res = run_monte_carlo_var(df, n_simulations=1000, horizon_days=10, seed=42)

    assert res["price_paths"].shape == (11, 1000)
    assert res["cvar_95"] <= res["var_95"]
    assert res["var_99"] <= res["var_95"]


def test_api_health_endpoint():
    """Verify FastAPI health check returns 200 OK."""
    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
