import os
import pandas as pd
import pandas.core.dtypes.common as _pd_common
if not hasattr(_pd_common, "infer_dtype_from_object"):
    _pd_common.infer_dtype_from_object = lambda x: type(x)
from evidently import Report, Dataset
from evidently.presets import DataDriftPreset
from src.models.ml_models import FEATURE_COLS


def run_drift_check(
    df: pd.DataFrame,
    recent_days: int = 90,
    out_html: str = "outputs/reports/data_drift_report.html",
) -> dict:
    """
    Compares historical reference data against the most recent trading window
    to detect covariate/feature distribution drift.
    """
    os.makedirs(os.path.dirname(out_html), exist_ok=True)

    ref_df = df[FEATURE_COLS].iloc[:-recent_days]
    cur_df = df[FEATURE_COLS].iloc[-recent_days:]

    report = Report([DataDriftPreset()])
    snapshot = report.run(
        reference_data=Dataset.from_pandas(ref_df),
        current_data=Dataset.from_pandas(cur_df),
    )

    snapshot.save_html(out_html)
    result_dict = snapshot.dict()

    print(f"[INFO] Evidently Data Drift Report saved to '{out_html}'")
    return result_dict


if __name__ == "__main__":
    data = pd.read_csv("data/processed/features_ml_ready.csv", index_col=0, parse_dates=True)
    run_drift_check(data, recent_days=90)
