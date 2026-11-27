import numpy as np
import pandas as pd
import mlflow
import mlflow.xgboost
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score
from xgboost import XGBClassifier


FEATURE_COLS = [
    "log_return",
    "vol_21d",
    "vol_63d",
    "macd",
    "ema_ratio",
    "rsi_14",
    "bb_zscore",
    "log_return_lag_1",
    "log_return_lag_2",
    "log_return_lag_3",
    "log_return_lag_5",
    "market_regime",
    "anomaly_score",
]


def train_xgboost_walk_forward(
    df: pd.DataFrame,
    n_splits: int = 5,
    experiment_name: str = "QuantPulse_Classical_ML",
) -> tuple[XGBClassifier, dict]:
    """
    Trains XGBoost using strict Walk-Forward TimeSeriesSplit CV
    and logs all parameters, fold metrics, and the final model to MLflow.
    """
    X = df[FEATURE_COLS]
    y = df["target_direction"]

    params = {
        "n_estimators": 200,
        "max_depth": 4,
        "learning_rate": 0.03,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "eval_metric": "logloss",
        "random_state": 42,
    }

    mlflow.set_experiment(experiment_name)
    tscv = TimeSeriesSplit(n_splits=n_splits)

    fold_metrics = {"accuracy": [], "roc_auc": [], "f1": []}

    with mlflow.start_run(run_name="XGBoost_WalkForward_Baseline"):
        mlflow.log_params(params)
        mlflow.log_param("n_splits", n_splits)
        mlflow.log_param("num_features", len(FEATURE_COLS))

        print("\n" + "=" * 55)
        print(" WALK-FORWARD CROSS-VALIDATION (XGBOOST)")
        print("=" * 55)

        for fold, (train_idx, val_idx) in enumerate(tscv.split(X), start=1):
            X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

            model = XGBClassifier(**params)
            model.fit(X_train, y_train, verbose=False)

            preds = model.predict(X_val)
            probs = model.predict_proba(X_val)[:, 1]

            acc = accuracy_score(y_val, preds)
            auc = roc_auc_score(y_val, probs)
            f1 = f1_score(y_val, preds)

            fold_metrics["accuracy"].append(acc)
            fold_metrics["roc_auc"].append(auc)
            fold_metrics["f1"].append(f1)

            mlflow.log_metric("fold_accuracy", acc, step=fold)
            mlflow.log_metric("fold_roc_auc", auc, step=fold)
            print(f"Fold {fold} | Acc: {acc:.4f} | ROC-AUC: {auc:.4f} | F1: {f1:.4f}")

        avg_acc = float(np.mean(fold_metrics["accuracy"]))
        avg_auc = float(np.mean(fold_metrics["roc_auc"]))
        avg_f1 = float(np.mean(fold_metrics["f1"]))

        mlflow.log_metric("mean_accuracy", avg_acc)
        mlflow.log_metric("mean_roc_auc", avg_auc)
        mlflow.log_metric("mean_f1", avg_f1)

        print("-" * 55)
        print(f"MEAN   | Acc: {avg_acc:.4f} | ROC-AUC: {avg_auc:.4f} | F1: {avg_f1:.4f}")
        print("=" * 55 + "\n")

        # Train final model on full dataset and log artifact to MLflow
        final_model = XGBClassifier(**params)
        final_model.fit(X, y, verbose=False)
        mlflow.xgboost.log_model(final_model, artifact_path="xgboost_model")

        print("[INFO] Run & model logged to MLflow successfully.")

    return final_model, {
        "mean_accuracy": avg_acc,
        "mean_roc_auc": avg_auc,
        "mean_f1": avg_f1,
    }
