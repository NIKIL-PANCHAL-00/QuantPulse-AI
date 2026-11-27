# QuantPulse AI

**End-to-End Multi-Modal Market Regime, Risk & Anomaly Intelligence System**

**Live Dashboard:** https://quantpulse-ai-uvdndj3z6vkb2znzhgzkxx.streamlit.app
**Live API Docs:** https://quantpulse-ai-1.onrender.com/docs *(Note: Free tier wakes in ~45s)*

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5+-EE4C2C?style=flat&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0+-189FDD?style=flat)](https://xgboost.readthedocs.io/)
[![Hugging Face](https://img.shields.io/badge/NLP-FinBERT-FFD21E?style=flat&logo=huggingface&logoColor=black)](https://huggingface.co/ProsusAI/finbert)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.165+-009688?style=flat&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.67+-FF4B4B?style=flat&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![MLflow](https://img.shields.io/badge/MLOps-MLflow-0194E2?style=flat&logo=mlflow&logoColor=white)](https://mlflow.org/)
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?style=flat&logo=docker&logoColor=white)](https://www.docker.com/)

QuantPulse AI is a production-oriented quantitative intelligence platform that fuses **structured financial time-series data** with **unstructured financial news** to detect latent market regimes, flag structural anomalies, quantify tail risk, and synthesize institutional-grade executive risk reports.

---

## System Architecture

```mermaid
flowchart TD
    A[yfinance OHLCV Data] --> B[Pandas Feature Engineering\nZero-Leakage Lags, RSI, MACD, BB]
    A2[Financial News Headlines] --> C[ProsusAI/FinBERT\n768-dim CLS Embeddings]

    B --> D[Statistical Diagnostics\nADF, KPSS, Skew, Kurtosis]
    B --> E[Pure NumPy Monte Carlo\n10,000 GBM Paths -> VaR & CVaR]
    B --> F[Gaussian HMM\n3-State Market Regimes]

    F --> G[Isolation Forest\nUnsupervised Anomaly Detection]
    G --> H[Walk-Forward XGBoost\nTimeSeriesSplit + MLflow]
    G --> I[PyTorch Multi-Modal Net\nBi-LSTM + Attention + FinBERT]
    C --> I

    H --> J[SHAP TreeExplainer\nGlobal & Local Drivers]
    H --> K[Evidently AI\nData Drift Monitoring]

    E --> L[GenAI Risk Analyst Agent\nGemini 2.5 Flash]
    F --> L
    G --> L
    J --> L

    L --> M[FastAPI Inference Server\nREST Endpoints]
    M --> N[Streamlit Dashboard\nLive KPIs, Plotly & Reports]
```
