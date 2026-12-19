import json
from typing import Dict, List

import joblib
import matplotlib
from plotly import data
matplotlib.use("Agg")  # Headless backend so scripts never block on GUI windows
import matplotlib.pyplot as plt
import numpy as np
import xgboost as xgb
import tensorflow as tf
import keras

from configs.config import (
    BEST_BASELINE_PATH,
    DATA_PROCESSED_DIR,
    LSTM_MODEL_PATH,
    METRICS_PATH,
    PREPROCESSOR_PATH,
    REPORTS_DIR,
    SAVED_MODELS_DIR,
)
from preprocessing.pipeline import ENGINEERED_SEQ_COLS


def plot_loss_curve() -> None:
    history = json.loads((SAVED_MODELS_DIR / "lstm_history.json").read_text(encoding="utf-8"))
    epochs = range(1, len(history["loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(epochs, history["loss"], label="Train MSE", linewidth=2)
    axes[0].plot(epochs, history["val_loss"], label="Val MSE", linewidth=2)
    axes[0].set_title("Multi-Input LSTM Loss Curve")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("MSE Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, history["mae"], label="Train MAE", linewidth=2)
    axes[1].plot(epochs, history["val_mae"], label="Val MAE", linewidth=2)
    axes[1].set_title("Multi-Input LSTM MAE Curve")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("MAE (tonnes/ha)")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    out = REPORTS_DIR / "loss_curve.png"
    plt.savefig(out, dpi=180)
    plt.close()
    print(f"Saved -> {out}")


def plot_predictions_and_residuals() -> None:
    preds = np.load(SAVED_MODELS_DIR / "lstm_test_preds.npz")
    y_test, y_pred = preds["y_test"], preds["y_pred"]
    residuals = y_test - y_pred

    # 1. Predicted vs Actual
    plt.figure(figsize=(6.5, 5.5))
    plt.scatter(y_test, y_pred, alpha=0.8, edgecolors="k", linewidths=0.5)
    lims = [min(y_test.min(), y_pred.min()) - 0.5, max(y_test.max(), y_pred.max()) + 0.5]
    plt.plot(lims, lims, "r--", linewidth=1.8, label="Ideal Fit (y = x)")
    plt.xlim(lims)
    plt.ylim(lims)
    plt.xlabel("Actual Yield (tonnes/ha)")
    plt.ylabel("Predicted Yield (tonnes/ha)")
    plt.title("Multi-Input LSTM: Predicted vs Actual Yield")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    out1 = REPORTS_DIR / "predicted_vs_actual.png"
    plt.savefig(out1, dpi=180)
    plt.close()
    print(f"Saved -> {out1}")

    # 2. Residual Plot
    plt.figure(figsize=(6.5, 4.8))
    plt.scatter(y_pred, residuals, alpha=0.8, edgecolors="k", linewidths=0.5)
    plt.axhline(0.0, color="r", linestyle="--", linewidth=1.6)
    plt.xlabel("Predicted Yield (tonnes/ha)")
    plt.ylabel("Residual (Actual - Predicted)")
    plt.title("Multi-Input LSTM: Residual Plot")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    out2 = REPORTS_DIR / "residual_plot.png"
    plt.savefig(out2, dpi=180)
    plt.close()
    print(f"Saved -> {out2}")


def plot_model_comparison() -> None:
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    models = list(metrics.keys())
    rmse_vals = [metrics[m]["RMSE"] for m in models]
    r2_vals = [metrics[m]["R2"] for m in models]

    order = np.argsort(rmse_vals)
    models = [models[i] for i in order]
    rmse_vals = [rmse_vals[i] for i in order]
    r2_vals = [r2_vals[i] for i in order]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    colors = ["#1f77b4" if m != "Multi-Input LSTM" else "#d95f02" for m in models]

    axes[0].barh(models, rmse_vals, color=colors)
    axes[0].set_title("Model Comparison — RMSE (Lower is Better)")
    axes[0].set_xlabel("RMSE (tonnes/ha)")
    axes[0].invert_yaxis()
    axes[0].grid(axis="x", alpha=0.3)

    axes[1].barh(models, r2_vals, color=colors)
    axes[1].set_title("Model Comparison — R² Score (Higher is Better)")
    axes[1].set_xlabel("R² Score")
    axes[1].set_xlim(min(r2_vals) - 0.02, 1.005)
    axes[1].invert_yaxis()
    axes[1].grid(axis="x", alpha=0.3)

    plt.tight_layout()
    out = REPORTS_DIR / "model_comparison.png"
    plt.savefig(out, dpi=180)
    plt.close()
    print(f"Saved -> {out}")

def compute_xgboost_shap_values(xgb_model, X: np.ndarray) -> np.ndarray:
    """Compute exact TreeSHAP values via XGBoost's native pred_contribs (XGBoost 3.x safe)."""
    dmat = xgb.DMatrix(X)
    contribs = xgb_model.get_booster().predict(dmat, pred_contribs=True)
    return contribs[:, :-1]  # Exclude the trailing base-value bias column

def generate_shap_and_temporal_xai() -> None:
    data = np.load(DATA_PROCESSED_DIR / "processed_data.npz")
    preprocessor = joblib.load(PREPROCESSOR_PATH)
    xgb_model = joblib.load(BEST_BASELINE_PATH)
    lstm_model = keras.models.load_model(LSTM_MODEL_PATH)

    # 1. Global SHAP Importance on XGBoost
    shap_values = compute_xgboost_shap_values(xgb_model, data["X_tab_test"])
    mean_abs_shap = np.mean(np.abs(shap_values), axis=0)
    feature_names = preprocessor.tab_feature_names_

    top_idx = np.argsort(mean_abs_shap)[-12:]
    plt.figure(figsize=(8.5, 5.5))
    plt.barh([feature_names[i] for i in top_idx], mean_abs_shap[top_idx], color="#2a9d8f")
    plt.xlabel("Mean |SHAP Value| (Impact on Predicted Yield)")
    plt.title("Top 12 Global Feature Drivers (SHAP TreeExplainer)")
    plt.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    out_shap = REPORTS_DIR / "shap_global_importance.png"
    plt.savefig(out_shap, dpi=180)
    plt.close()
    print(f"Saved -> {out_shap}")

    # 2. Temporal Weather Attribution Heatmap for Multi-Input LSTM (Input x Gradient)
    X_seq_t = tf.convert_to_tensor(data["X_seq_test"], dtype=tf.float32)
    X_stat_t = tf.convert_to_tensor(data["X_static_test"], dtype=tf.float32)

    with tf.GradientTape() as tape:
        tape.watch(X_seq_t)
        preds = lstm_model([X_seq_t, X_stat_t], training=False)
    grads = tape.gradient(preds, X_seq_t)

    # Shape: (timesteps=6, features=11)
    temporal_attr = np.mean(np.abs(grads.numpy() * data["X_seq_test"]), axis=0)

    plt.figure(figsize=(10.5, 4.8))
    im = plt.imshow(temporal_attr, aspect="auto", cmap="YlOrRd")
    plt.colorbar(im, label="Mean |Input × Gradient| Sensitivity")
    plt.yticks(range(temporal_attr.shape[0]), [f"Month {i + 1}" for i in range(temporal_attr.shape[0])])
    plt.xticks(range(len(ENGINEERED_SEQ_COLS)), ENGINEERED_SEQ_COLS, rotation=35, ha="right")
    plt.title("Multi-Input LSTM: Growing-Season Weather Sensitivity by Month")
    plt.tight_layout()
    out_temp = REPORTS_DIR / "lstm_temporal_importance.png"
    plt.savefig(out_temp, dpi=180)
    plt.close()
    print(f"Saved -> {out_temp}")


def explain_single_prediction(
    xgb_model,
    X_tab_single: np.ndarray,
    feature_names: List[str],
    top_k: int = 6,
) -> List[Dict[str, float]]:
    """Return top_k positive/negative SHAP drivers for a single API prediction."""
    vals = compute_xgboost_shap_values(xgb_model, X_tab_single).ravel()
    top_idx = np.argsort(np.abs(vals))[::-1][:top_k]
    return [
        {
            "feature": feature_names[i],
            "shap_impact": round(float(vals[i]), 4),
            "direction": "increases yield" if vals[i] >= 0 else "decreases yield",
        }
        for i in top_idx
    ]


if __name__ == "__main__":
    plot_loss_curve()
    plot_predictions_and_residuals()
    plot_model_comparison()
    generate_shap_and_temporal_xai()
    print("\nAll evaluation and Explainable AI visuals generated in reports/.")