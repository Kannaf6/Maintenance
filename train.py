from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

from src.data_utils import (
    load_cmapss, add_train_rul, make_train_windows, make_test_windows,
    FEATURE_COLS, WINDOW_SIZE, RUL_CAP
)

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)
Path("models").mkdir(exist_ok=True)
Path("outputs").mkdir(exist_ok=True)

def build_model(input_shape):
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=input_shape),
        tf.keras.layers.LSTM(64, return_sequences=True),
        tf.keras.layers.Dropout(0.20),
        tf.keras.layers.LSTM(32),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dropout(0.15),
        tf.keras.layers.Dense(1, activation="linear"),
    ])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="mse",
        metrics=[tf.keras.metrics.MeanAbsoluteError(name="mae")],
    )
    return model

def main():
    train_raw, test_raw, rul = load_cmapss()
    train_df = add_train_rul(train_raw)

    # Split by engine, not by rows, to prevent time-window leakage across splits.
    engine_ids = train_df["unit"].unique()
    train_ids, val_ids = train_test_split(
        engine_ids, test_size=0.20, random_state=SEED
    )
    train_part = train_df[train_df.unit.isin(train_ids)].copy()
    val_part = train_df[train_df.unit.isin(val_ids)].copy()

    scaler = StandardScaler()
    scaler.fit(train_part[FEATURE_COLS])
    X_train, y_train = make_train_windows(train_part, scaler)
    X_val, y_val = make_train_windows(val_part, scaler)

    print("Train windows:", X_train.shape, "Validation windows:", X_val.shape)
    model = build_model((WINDOW_SIZE, len(FEATURE_COLS)))
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=8, restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=4, min_lr=1e-5
        ),
        tf.keras.callbacks.ModelCheckpoint(
            "models/best_model.keras", monitor="val_loss",
            save_best_only=True
        ),
    ]
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=60,
        batch_size=128,
        callbacks=callbacks,
        verbose=1,
    )
    model = tf.keras.models.load_model("models/best_model.keras")
    model.save("models/rul_lstm.keras")
    joblib.dump(scaler, "models/scaler.joblib")

    # Official test protocol: one prediction for the final observed window of each engine.
    X_test, unit_ids = make_test_windows(test_raw, scaler)
    y_test = np.asarray([rul[u-1] for u in unit_ids], dtype=np.float32)
    predictions = model.predict(X_test, verbose=0).reshape(-1)
    predictions = np.maximum(predictions, 0)

    metrics = {
        "MAE_cycles": float(mean_absolute_error(y_test, predictions)),
        "RMSE_cycles": float(np.sqrt(mean_squared_error(y_test, predictions))),
        "R2": float(r2_score(y_test, predictions)),
        "test_engines": int(len(y_test)),
        "window_size": WINDOW_SIZE,
        "rul_cap": RUL_CAP,
    }
    Path("outputs/metrics.json").write_text(json.dumps(metrics, indent=2))
    results = pd.DataFrame({
        "unit": unit_ids, "actual_RUL": y_test, "predicted_RUL": predictions
    })
    results.to_csv("outputs/test_predictions.csv", index=False)

    plt.figure(figsize=(8, 5))
    plt.plot(history.history["loss"], label="Training loss")
    plt.plot(history.history["val_loss"], label="Validation loss")
    plt.xlabel("Epoch")
    plt.ylabel("MSE loss")
    plt.title("LSTM training history")
    plt.legend()
    plt.tight_layout()
    plt.savefig("outputs/training_history.png", dpi=160)
    plt.close()

    plt.figure(figsize=(6, 6))
    plt.scatter(y_test, predictions, alpha=0.75)
    lim = max(float(y_test.max()), float(predictions.max()), 1)
    plt.plot([0, lim], [0, lim], linestyle="--")
    plt.xlabel("Actual RUL (cycles)")
    plt.ylabel("Predicted RUL (cycles)")
    plt.title("Test-set RUL predictions")
    plt.tight_layout()
    plt.savefig("outputs/actual_vs_predicted.png", dpi=160)
    plt.close()

    print("\nTEST METRICS")
    print(json.dumps(metrics, indent=2))
    print("\nSaved model, scaler, metrics, predictions and plots.")

if __name__ == "__main__":
    main()
