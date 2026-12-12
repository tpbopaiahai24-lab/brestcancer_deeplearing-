"""Persist and reuse the trained Keras model and its matching preprocessing state."""
from __future__ import annotations

import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


def save_preprocessor(preprocessor, path: str):
    destination = Path(path)
    temporary = destination.with_name(destination.stem + ".tmp" + destination.suffix)
    joblib.dump(preprocessor, temporary)
    os.replace(temporary, destination)


def load_preprocessor(path: str):
    return joblib.load(path)


def predict_frame(model, preprocessor, frame: pd.DataFrame, feature_columns: list[str],
                  class_names: list[str], architecture: str, feature_types: dict | None = None):
    if frame.empty:
        raise ValueError("Prediction CSV has no data rows.")
    if frame.columns.duplicated().any():
        raise ValueError("Prediction data has duplicate column names. Rename them before uploading.")
    missing = [column for column in feature_columns if column not in frame.columns]
    if missing:
        raise ValueError("Prediction data is missing required features: " + ", ".join(missing))
    data = frame.loc[:, feature_columns].copy()
    for column in data.columns:
        numeric = (feature_types or {}).get(column) == "numeric" or (
            feature_types is None and pd.api.types.is_numeric_dtype(data[column]))
        if numeric:
            data[column] = pd.to_numeric(data[column], errors="coerce").replace([np.inf, -np.inf], np.nan)
        else:
            data[column] = data[column].astype("string").fillna("__MISSING__").astype(str)
    X = preprocessor.transform(data).astype("float32")
    if architecture == "1D-CNN":
        X = X[..., np.newaxis]
    scores = np.asarray(model.predict(X, verbose=0))
    if len(class_names) == 2:
        scores = scores.reshape(-1)
        labels = (scores >= .5).astype(int)
        confidence = np.maximum(scores, 1 - scores)
        probabilities = np.column_stack([1 - scores, scores])
    else:
        labels = scores.argmax(axis=1)
        confidence = scores.max(axis=1)
        probabilities = scores
    result = pd.DataFrame({"prediction": [class_names[i] for i in labels],
                           "confidence": confidence})
    for i, class_name in enumerate(class_names):
        result[f"probability_{class_name}"] = probabilities[:, i]
    return result


def save_metadata(metadata: dict, path: str):
    destination = Path(path)
    temporary = destination.with_name(destination.stem + ".tmp" + destination.suffix)
    temporary.write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")
    os.replace(temporary, destination)


def save_json(payload: dict, path: str):
    destination = Path(path)
    temporary = destination.with_name(destination.stem + ".tmp" + destination.suffix)
    temporary.write_text(json.dumps(payload, indent=2, default=float), encoding="utf-8")
    os.replace(temporary, destination)
