import json
from typing import Dict

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

from configs.config import (
    BEST_BASELINE_PATH,
    DATA_PROCESSED_DIR,
    METRICS_PATH,
    REPORTS_DIR,
)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute MAE, MSE, RMSE, R2, and MAPE (%) for regression evaluation."""
    mae = float(mean_absolute_error(y_true, y_pred))
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_true, y_pred))
    mape = float(np.mean(np.abs((y_true - y_pred) / np.maximum(np.abs(y_true), 1e-6))) * 100.0)
    return {
        "MAE": round(mae, 4),
        "MSE": round(mse, 4),
        "RMSE": round(rmse, 4),
        "R2": round(r2, 4),
        "MAPE": round(mape, 2),
    }


def train_and_evaluate_baselines() -> pd.DataFrame:
    data = np.load(DATA_PROCESSED_DIR / "processed_data.npz")
    X_train, y_train = data["X_tab_train"], data["y_train"]
    X_val, y_val = data["X_tab_val"], data["y_val"]
    X_test, y_test = data["X_tab_test"], data["y_test"]

    # Combine train + val for final baseline fit after checking val performance
    X_train_full = np.vstack([X_train, X_val])
    y_train_full = np.concatenate([y_train, y_val])

    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(max_depth=8, min_samples_leaf=3, random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=200, max_depth=12, random_state=42, n_jobs=-1),
        "SVR": SVR(kernel="rbf", C=10.0, epsilon=0.1),
        "XGBoost": XGBRegressor(
            n_estimators=250,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=42,
        ),
    }

    existing_metrics = {}
    if METRICS_PATH.exists():
        existing_metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))

    results = []
    for name, model in models.items():
        model.fit(X_train_full, y_train_full)
        y_pred = model.predict(X_test)
        m = compute_metrics(y_test, y_pred)
        existing_metrics[name] = m
        results.append({"Model": name, **m})

        if name == "XGBoost":
            joblib.dump(model, BEST_BASELINE_PATH)
            print(f"Saved XGBoost model -> {BEST_BASELINE_PATH}")

    METRICS_PATH.write_text(json.dumps(existing_metrics, indent=2), encoding="utf-8")

    summary_df = pd.DataFrame(results).sort_values("RMSE").reset_index(drop=True)
    csv_path = REPORTS_DIR / "baseline_comparison.csv"
    summary_df.to_csv(csv_path, index=False)

    print("\n=== Baseline Model Comparison (Test Set) ===")
    print(summary_df.to_string(index=False))
    print(f"\nSaved metrics -> {METRICS_PATH}")
    print(f"Saved table   -> {csv_path}")
    return summary_df


if __name__ == "__main__":
    train_and_evaluate_baselines()