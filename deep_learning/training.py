"""Keras training with validation-only epoch selection and a held-out test set."""
from __future__ import annotations

import time
import os
from pathlib import Path

import numpy as np
import pandas as pd

from .cnn_model import build_cnn
from .data_preprocessing import fit_full_training_preprocessor
from .dnn_model import build_dnn


def _shape(x, architecture):
    return x[..., np.newaxis] if architecture == "1D-CNN" else x


def train_experiment(prepared, architecture: str, config: dict, model_path: str,
                     progress_callback=None) -> dict:
    """Train on a train/validation split, select epochs, refit train-only, test once."""
    import tensorflow as tf

    if architecture not in {"DNN", "1D-CNN"}:
        raise ValueError("Choose either the DNN or experimental 1D-CNN architecture.")
    if int(config.get("epochs", 0)) < 1 or int(config.get("batch_size", 0)) < 1:
        raise ValueError("Epoch count and batch size must be positive integers.")
    if not 1 <= int(config.get("hidden_layers", 0)) <= 12:
        raise ValueError("Hidden layer count must be between 1 and 12.")
    if int(config.get("neurons", 0)) < 1:
        raise ValueError("Each hidden layer needs at least one neuron.")
    if config.get("activation") not in {"relu", "tanh", "elu"}:
        raise ValueError("Activation must be ReLU, tanh, or ELU.")
    if config.get("optimizer", "").lower() not in {"adam", "rmsprop", "sgd"}:
        raise ValueError("Optimizer must be Adam, RMSprop, or SGD.")
    if config.get("early_stopping", True) and int(config.get("patience", 0)) < 1:
        raise ValueError("Early stopping patience must be at least one epoch.")
    if not 0 <= float(config.get("dropout", -1)) < 1:
        raise ValueError("Dropout must be between 0 and 1.")
    if float(config.get("learning_rate", 0)) <= 0:
        raise ValueError("Learning rate must be greater than zero.")
    tf.keras.utils.set_random_seed(int(config.get("seed", 42)))
    builder = build_dnn if architecture == "DNN" else build_cnn
    num_classes = len(prepared.class_names)
    first_model = builder(prepared.X_train.shape[1], num_classes, config)

    class Progress(tf.keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            if progress_callback:
                progress_callback(epoch + 1, int(config["epochs"]), logs or {})

    callbacks = [Progress()]
    if config.get("early_stopping", True):
        callbacks.append(tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=int(config["patience"]),
                                                          restore_best_weights=True, min_delta=1e-4))
    start = time.perf_counter()
    first_history = first_model.fit(_shape(prepared.X_train, architecture), prepared.y_train,
                                    validation_data=(_shape(prepared.X_validation, architecture),
                                                     prepared.y_validation),
                                    epochs=int(config["epochs"]), batch_size=int(config["batch_size"]),
                                    callbacks=callbacks, verbose=0, shuffle=True)
    val_loss = first_history.history.get("val_loss", [])
    selected_epochs = (int(np.argmin(val_loss)) + 1) if val_loss and config.get("early_stopping", True) else int(config["epochs"])
    del first_model

    x_fit, x_test, fitted_preprocessor = fit_full_training_preprocessor(
        prepared.X_train_validation_raw, prepared.X_test_raw)
    final_model = builder(x_fit.shape[1], num_classes, config)
    final_model.fit(_shape(x_fit, architecture), prepared.y_train_validation,
                    epochs=max(1, selected_epochs), batch_size=int(config["batch_size"]),
                    verbose=0, shuffle=True)
    training_seconds = time.perf_counter() - start
    destination = Path(model_path)
    temporary = destination.with_name(destination.stem + ".tmp.keras")
    try:
        final_model.save(str(temporary))
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()
    probabilities = final_model.predict(_shape(x_test, architecture), verbose=0)
    if num_classes == 2:
        probabilities = np.asarray(probabilities).reshape(-1)
    else:
        probabilities = np.asarray(probabilities)
    feature_defaults = {}
    for column in prepared.feature_columns:
        values = prepared.X_train_validation_raw[column]
        if pd.api.types.is_numeric_dtype(values.dtype):
            median = values.median()
            feature_defaults[column] = float(median) if np.isfinite(median) else 0.0
        else:
            modes = values.mode(dropna=True)
            feature_defaults[column] = str(modes.iloc[0]) if not modes.empty else ""
    return {"model": final_model, "preprocessor": fitted_preprocessor,
            "history": first_history.history, "training_seconds": float(training_seconds),
            "selected_epochs": int(max(1, selected_epochs)), "test_features": x_test,
            "test_labels": prepared.y_test, "probabilities": probabilities,
            "label_encoder": prepared.label_encoder, "feature_columns": prepared.feature_columns,
            "feature_defaults": feature_defaults,
            "class_names": prepared.class_names, "task": prepared.task,
            "test_raw": prepared.X_test_raw, "model_path": model_path}
