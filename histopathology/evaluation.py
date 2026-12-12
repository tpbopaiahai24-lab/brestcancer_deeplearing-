"""Patient-level metrics, calibration, uncertainty, and visual explanations."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score, average_precision_score)


def aggregate_patient_probabilities(manifest: pd.DataFrame, image_probabilities: np.ndarray,
                                    class_names: list[str]) -> pd.DataFrame:
    rows = manifest[["patient_id", "label_index"]].copy()
    for i, name in enumerate(class_names):
        rows[f"p_{i}"] = image_probabilities[:, i]
    patient = rows.groupby("patient_id", as_index=False).agg({"label_index": "first", **{f"p_{i}": "mean" for i in range(len(class_names))}})
    patient["probabilities"] = patient[[f"p_{i}" for i in range(len(class_names))]].values.tolist()
    return patient


def fit_temperature(probabilities: np.ndarray, labels: np.ndarray) -> float:
    """Fit scalar temperature on validation only; expects multiclass probabilities."""
    probs = np.clip(np.asarray(probabilities, dtype=float), 1e-7, 1.0)
    logits = np.log(probs)
    def nll(log_temp):
        temp = np.exp(log_temp)
        z = logits / temp
        z -= z.max(axis=1, keepdims=True)
        calibrated = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
        return -np.log(np.clip(calibrated[np.arange(len(labels)), labels], 1e-12, 1)).mean()
    return float(np.exp(minimize_scalar(nll, bounds=(-3, 3), method="bounded").x))


def apply_temperature(probabilities: np.ndarray, temperature: float) -> np.ndarray:
    logits = np.log(np.clip(np.asarray(probabilities, dtype=float), 1e-7, 1.0)) / max(float(temperature), 1e-4)
    logits -= logits.max(axis=1, keepdims=True)
    values = np.exp(logits)
    return values / values.sum(axis=1, keepdims=True)


def calibration_error(probabilities: np.ndarray, labels: np.ndarray, bins: int = 10) -> float:
    confidence = probabilities.max(axis=1)
    predicted = probabilities.argmax(axis=1)
    error = 0.0
    for low, high in zip(np.linspace(0, 1, bins, endpoint=False), np.linspace(0, 1, bins + 1)[1:]):
        mask = (confidence > low) & (confidence <= high)
        if mask.any():
            error += mask.mean() * abs((predicted[mask] == labels[mask]).mean() - confidence[mask].mean())
    return float(error)


def bootstrap_metric_ci(labels, predictions, metric, repeats=1000, seed=42):
    """Patient-level percentile bootstrap interval; resamples patients, not image tiles."""
    y, p = np.asarray(labels), np.asarray(predictions)
    if len(y) < 2:
        return [None, None]
    rng = np.random.default_rng(seed)
    values = []
    # Stratified resampling at the patient level preserves each class and makes
    # ROC-AUC and specificity intervals defined in small test cohorts.
    strata = [np.flatnonzero(y == label) for label in np.unique(y)]
    for _ in range(repeats):
        idx = np.concatenate([rng.choice(group, size=len(group), replace=True) for group in strata])
        try:
            score = metric(y[idx], p[idx])
            if np.isfinite(score):
                values.append(float(score))
        except ValueError:
            pass
    if not values:
        return [None, None]
    return [float(np.quantile(values, .025)), float(np.quantile(values, .975))]


def evaluate_patient_predictions(patient_frame, calibrated_probabilities, class_names, training_seconds,
                                 confidence_threshold=.65, distance_threshold=None, distances=None):
    y = patient_frame["label_index"].to_numpy(dtype=int)
    probs = np.asarray(calibrated_probabilities)
    pred = probs.argmax(axis=1)
    confidence = probs.max(axis=1)
    status = np.where(confidence < confidence_threshold, "Unable to assess — needs review", "Model suggestion")
    if distances is not None and distance_threshold is not None:
        status = np.where(np.asarray(distances) > distance_threshold, "Outside training reference — needs review", status)
    metric_funcs = {
        "accuracy": accuracy_score,
        "balanced_accuracy": balanced_accuracy_score,
        "macro_precision": lambda a, b: precision_score(a, b, average="macro", zero_division=0),
        "macro_recall": lambda a, b: recall_score(a, b, average="macro", zero_division=0),
        "macro_f1": lambda a, b: f1_score(a, b, average="macro", zero_division=0),
        "macro_specificity": lambda a, b: float(np.mean([
            np.sum((a != k) & (b != k)) / max(1, np.sum(a != k)) for k in range(len(class_names))])),
    }
    metrics = {name: {"value": float(fn(y, pred)), "ci95": bootstrap_metric_ci(y, pred, fn)} for name, fn in metric_funcs.items()}
    try:
        if len(class_names) == 2:
            metrics["roc_auc"] = {"value": float(roc_auc_score(y, probs[:, 1])),
                                   "ci95": bootstrap_metric_ci(y, probs[:, 1], roc_auc_score)}
            metrics["average_precision"] = {"value": float(average_precision_score(y, probs[:, 1])),
                                             "ci95": bootstrap_metric_ci(y, probs[:, 1], average_precision_score)}
    except ValueError:
        metrics["roc_auc"] = {"value": None, "ci95": [None, None]}
    metrics["expected_calibration_error"] = {"value": calibration_error(probs, y), "ci95": [None, None]}
    metrics["training_seconds"] = {"value": float(training_seconds), "ci95": [None, None]}
    report = classification_report(y, pred, labels=np.arange(len(class_names)), target_names=class_names,
                                   output_dict=True, zero_division=0)
    output = patient_frame[["patient_id", "label_index"]].copy()
    output["true_label"] = [class_names[i] for i in y]
    output["predicted_label"] = [class_names[i] for i in pred]
    output["confidence"] = confidence
    output["review_status"] = status
    for i, name in enumerate(class_names):
        output[f"probability_{name}"] = probs[:, i]
    return metrics, report, confusion_matrix(y, pred, labels=np.arange(len(class_names))), output
