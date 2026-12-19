import argparse
import json
from typing import Dict

import numpy as np
import optuna
import tensorflow as tf
import keras
from keras import layers

from configs.config import (
    DATA_PROCESSED_DIR,
    LSTM_CONFIG,
    LSTM_MODEL_PATH,
    METRICS_PATH,
    SAVED_MODELS_DIR,
)
from models.baselines import compute_metrics

# Reproducibility
tf.keras.utils.set_random_seed(42)


def build_multi_input_lstm(
    seq_shape: tuple,
    static_dim: int,
    lstm_units_1: int = 64,
    lstm_units_2: int = 32,
    dense_units: int = 32,
    dropout_rate: float = 0.2,
    learning_rate: float = 3e-3,
) -> keras.Model:
    """Two-branch Keras model: LSTM for weather sequences + Dense for static crop/soil features."""
    # Branch A: Temporal weather sequence
    seq_input = keras.Input(shape=seq_shape, name="weather_sequence")
    x_seq = layers.LSTM(lstm_units_1, return_sequences=True)(seq_input)
    x_seq = layers.Dropout(dropout_rate)(x_seq)
    x_seq = layers.LSTM(lstm_units_2, return_sequences=False)(x_seq)
    x_seq = layers.Dropout(dropout_rate)(x_seq)

    # Branch B: Static crop, district, season, and soil features
    static_input = keras.Input(shape=(static_dim,), name="static_features")
    x_stat = layers.Dense(dense_units, activation="relu")(static_input)
    x_stat = layers.BatchNormalization()(x_stat)
    x_stat = layers.Dropout(dropout_rate * 0.5)(x_stat)

    # Fusion head
    merged = layers.Concatenate()([x_seq, x_stat])
    z = layers.Dense(32, activation="relu")(merged)
    z = layers.Dense(16, activation="relu")(z)
    output = layers.Dense(1, activation="linear", name="yield_output")(z)

    model = keras.Model(inputs=[seq_input, static_input], outputs=output, name="Multi_Input_LSTM")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="mse",
        metrics=["mae"],
    )
    return model


def tune_hyperparameters(data: dict, n_trials: int = 10) -> Dict:
    """Run Optuna search on the validation split."""
    seq_shape = data["X_seq_train"].shape[1:]
    static_dim = data["X_static_train"].shape[1]

    def objective(trial: optuna.Trial) -> float:
        params = {
            "lstm_units_1": trial.suggest_categorical("lstm_units_1", [32, 64, 96]),
            "lstm_units_2": trial.suggest_categorical("lstm_units_2", [16, 32, 48]),
            "dense_units": trial.suggest_categorical("dense_units", [16, 32, 64]),
            "dropout_rate": trial.suggest_float("dropout_rate", 0.1, 0.35, step=0.05),
            "learning_rate": trial.suggest_float("learning_rate", 5e-4, 5e-3, log=True),
        }
        batch_size = trial.suggest_categorical("batch_size", [16, 32])

        model = build_multi_input_lstm(seq_shape, static_dim, **params)
        early_stop = keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=10, restore_best_weights=True
        )
        history = model.fit(
            [data["X_seq_train"], data["X_static_train"]],
            data["y_train"],
            validation_data=([data["X_seq_val"], data["X_static_val"]], data["y_val"]),
            epochs=60,
            batch_size=batch_size,
            callbacks=[early_stop],
            verbose=0,
        )
        return float(min(history.history["val_loss"]))

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=n_trials)
    print(f"Optuna best val_loss: {study.best_value:.4f} | Params: {study.best_params}")
    return study.best_params


def train_lstm(use_optuna: bool = False, n_trials: int = 10) -> None:
    npz = np.load(DATA_PROCESSED_DIR / "processed_data.npz")
    data = {k: npz[k] for k in npz.files}

    seq_shape = data["X_seq_train"].shape[1:]
    static_dim = data["X_static_train"].shape[1]

    cfg = dict(LSTM_CONFIG)
    cfg["learning_rate"] = 3e-3
    cfg["epochs"] = 150
    cfg["patience"] = 20

    if use_optuna:
        print(f"Running Optuna hyperparameter search ({n_trials} trials)...")
        best_params = tune_hyperparameters(data, n_trials=n_trials)
        cfg.update(best_params)

    model = build_multi_input_lstm(
        seq_shape=seq_shape,
        static_dim=static_dim,
        lstm_units_1=cfg["lstm_units_1"],
        lstm_units_2=cfg["lstm_units_2"],
        dense_units=cfg["dense_units"],
        dropout_rate=cfg["dropout_rate"],
        learning_rate=cfg["learning_rate"],
    )
    model.summary()

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=cfg["patience"],
            restore_best_weights=True,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=8,
            min_lr=1e-5,
            verbose=1,
        ),
        keras.callbacks.ModelCheckpoint(
            filepath=str(LSTM_MODEL_PATH),
            monitor="val_loss",
            save_best_only=True,
        ),
    ]

    history = model.fit(
        [data["X_seq_train"], data["X_static_train"]],
        data["y_train"],
        validation_data=([data["X_seq_val"], data["X_static_val"]], data["y_val"]),
        epochs=cfg["epochs"],
        batch_size=cfg["batch_size"],
        callbacks=callbacks,
        verbose=1,
    )

    # Evaluate best checkpoint on Test set
    best_model = keras.models.load_model(LSTM_MODEL_PATH)
    y_test = data["y_test"]
    y_pred = best_model.predict([data["X_seq_test"], data["X_static_test"]], verbose=0).ravel()

    lstm_metrics = compute_metrics(y_test, y_pred)
    print("\n=== Multi-Input LSTM (Test Set) ===")
    for k, v in lstm_metrics.items():
        print(f"  {k}: {v}")

    # Update shared metrics.json
    all_metrics = {}
    if METRICS_PATH.exists():
        all_metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    all_metrics["Multi-Input LSTM"] = lstm_metrics
    METRICS_PATH.write_text(json.dumps(all_metrics, indent=2), encoding="utf-8")

    # Save history, predictions, and residual std for confidence intervals
    history_clean = {k: [float(x) for x in v] for k, v in history.history.items()}
    (SAVED_MODELS_DIR / "lstm_history.json").write_text(
        json.dumps(history_clean, indent=2), encoding="utf-8"
    )
    np.savez(SAVED_MODELS_DIR / "lstm_test_preds.npz", y_test=y_test, y_pred=y_pred)

    residuals = y_test - y_pred
    metadata = {
        "model_version": "1.0.0",
        "lstm_residual_std": round(float(np.std(residuals)), 4),
        "best_config": cfg,
    }
    (SAVED_MODELS_DIR / "model_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(f"\nSaved LSTM model -> {LSTM_MODEL_PATH}")
    print(f"Updated metrics  -> {METRICS_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Multi-Input LSTM model.")
    parser.add_argument("--tune", action="store_true", help="Run Optuna tuning before final training.")
    parser.add_argument("--trials", type=int, default=10, help="Number of Optuna trials.")
    args = parser.parse_args()
    train_lstm(use_optuna=args.tune, n_trials=args.trials)