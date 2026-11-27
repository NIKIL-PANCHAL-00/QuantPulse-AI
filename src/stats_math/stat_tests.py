import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.stattools import adfuller, kpss


def run_statistical_diagnostics(df: pd.DataFrame) -> dict:
    """Runs Stationarity (ADF, KPSS) and Distribution (Skew, Kurtosis, JB) tests."""
    close_series = df["Close"].dropna()
    return_series = df["log_return"].dropna()

    # 1. ADF Test (H0: Non-stationary / Unit root exists)
    adf_close = adfuller(close_series)
    adf_ret = adfuller(return_series)

    # 2. KPSS Test (H0: Stationary)
    kpss_ret = kpss(return_series, regression="c", nlags="auto")

    # 3. Higher Moments & Normality (Jarque-Bera Test)
    skewness = stats.skew(return_series)
    kurtosis = stats.kurtosis(return_series)  # Excess kurtosis (>0 = fat tails)
    jb_stat, jb_pval = stats.jarque_bera(return_series)

    report = {
        "Close_ADF_pvalue": round(adf_close[1], 5),
        "LogReturn_ADF_pvalue": round(adf_ret[1], 5),
        "LogReturn_KPSS_pvalue": round(kpss_ret[1], 5),
        "Skewness": round(float(skewness), 4),
        "Excess_Kurtosis": round(float(kurtosis), 4),
        "JarqueBera_pvalue": round(float(jb_pval), 6),
    }

    print("\n" + "=" * 50)
    print(" STATISTICAL DIAGNOSTICS REPORT")
    print("=" * 50)
    print(f"Close Price ADF p-value : {report['Close_ADF_pvalue']} "
          f"({'Stationary' if report['Close_ADF_pvalue'] < 0.05 else 'Non-Stationary'})")
    print(f"Log Return ADF p-value  : {report['LogReturn_ADF_pvalue']} "
          f"({'Stationary' if report['LogReturn_ADF_pvalue'] < 0.05 else 'Non-Stationary'})")
    print(f"Log Return KPSS p-value : {report['LogReturn_KPSS_pvalue']} "
          f"({'Stationary' if report['LogReturn_KPSS_pvalue'] > 0.05 else 'Non-Stationary'})")
    print(f"Return Skewness         : {report['Skewness']}")
    print(f"Return Excess Kurtosis  : {report['Excess_Kurtosis']} (Fat Tails if > 0)")
    print(f"Jarque-Bera p-value     : {report['JarqueBera_pvalue']} "
          f"({'Normal' if report['JarqueBera_pvalue'] > 0.05 else 'Non-Normal / Fat-Tailed'})")
    print("=" * 50 + "\n")

    return report
