"""Metrics and plotting helpers driven only by held-out model predictions."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, classification_report,
                             confusion_matrix, f1_score, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.preprocessing import label_binarize


def evaluate_predictions(y_true, probabilities, class_names: list[str], training_seconds: float):
    n_classes = len(class_names)
    if n_classes == 2:
        p = np.asarray(probabilities).reshape(-1)
        pred = (p >= 0.5).astype(int)
        auc = float(roc_auc_score(y_true, p)) if len(np.unique(y_true)) == 2 else None
        ap = float(average_precision_score(y_true, p)) if len(np.unique(y_true)) == 2 else None
    else:
        p = np.asarray(probabilities)
        pred = np.argmax(p, axis=1)
        auc = float(roc_auc_score(y_true, p, multi_class="ovr", average="macro"))
        ap = float(average_precision_score(label_binarize(y_true, classes=np.arange(n_classes)), p,
                                           average="macro"))
    report = classification_report(y_true, pred, labels=np.arange(n_classes),
                                   target_names=[str(c) for c in class_names], output_dict=True,
                                   zero_division=0)
    return {"task": "binary" if n_classes == 2 else "multiclass",
            "accuracy": float(accuracy_score(y_true, pred)),
            "precision": float(precision_score(y_true, pred, average="weighted", zero_division=0)),
            "recall": float(recall_score(y_true, pred, average="weighted", zero_division=0)),
            "f1": float(f1_score(y_true, pred, average="weighted", zero_division=0)),
            "roc_auc": auc, "average_precision": ap,
            "confusion_matrix": confusion_matrix(y_true, pred, labels=np.arange(n_classes)).tolist(),
            "classification_report": report,
            "training_seconds": float(training_seconds),
            "prediction": pred.tolist()}


def training_figure(history):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    epochs = np.arange(1, len(history.get("loss", [])) + 1)
    axes[0].plot(epochs, history.get("accuracy", []), label="Training")
    if "val_accuracy" in history:
        axes[0].plot(epochs, history["val_accuracy"], label="Validation")
    axes[0].set(title="Accuracy by epoch", xlabel="Epoch", ylabel="Accuracy")
    axes[1].plot(epochs, history.get("loss", []), label="Training")
    if "val_loss" in history:
        axes[1].plot(epochs, history["val_loss"], label="Validation")
    axes[1].set(title="Loss by epoch", xlabel="Epoch", ylabel="Loss")
    for ax in axes:
        ax.grid(alpha=.25); ax.legend()
    fig.tight_layout()
    return fig


def confusion_figure(metrics, class_names):
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay
    fig, ax = plt.subplots(figsize=(max(4, len(class_names) * .7), max(3.5, len(class_names) * .6)))
    ConfusionMatrixDisplay(np.asarray(metrics["confusion_matrix"]), display_labels=class_names).plot(
        ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.set_title("Held-out test confusion matrix")
    fig.tight_layout()
    return fig


def roc_pr_figure(y_true, probabilities, class_names):
    import matplotlib.pyplot as plt
    from sklearn.metrics import auc
    n_classes = len(class_names)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    if n_classes == 2:
        scores = np.asarray(probabilities).reshape(-1)
        fpr, tpr, _ = roc_curve(y_true, scores)
        precision, recall, _ = precision_recall_curve(y_true, scores)
        axes[0].plot(fpr, tpr, label=f"Positive class (AUC {auc(fpr, tpr):.3f})")
        axes[1].plot(recall, precision, label=f"Positive class (AP {average_precision_score(y_true, scores):.3f})")
    else:
        binary_y = label_binarize(y_true, classes=np.arange(n_classes))
        scores = np.asarray(probabilities)
        fpr, tpr, _ = roc_curve(binary_y.ravel(), scores.ravel())
        precision, recall, _ = precision_recall_curve(binary_y.ravel(), scores.ravel())
        axes[0].plot(fpr, tpr, label=f"Micro-average (AUC {auc(fpr, tpr):.3f})")
        axes[1].plot(recall, precision, label=f"Micro-average (AP {average_precision_score(binary_y, scores, average='micro'):.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", alpha=.5)
    axes[0].set(title="ROC curve", xlabel="False positive rate", ylabel="True positive rate", xlim=(0, 1), ylim=(0, 1.02))
    axes[1].set(title="Precision-recall curve", xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1.02))
    for ax in axes:
        ax.grid(alpha=.25); ax.legend()
    fig.tight_layout()
    return fig


def summary_figure(metrics):
    import matplotlib.pyplot as plt
    keys = ["accuracy", "precision", "recall", "f1"]
    vals = [metrics[k] for k in keys]
    if metrics["roc_auc"] is not None:
        keys.append("roc_auc"); vals.append(metrics["roc_auc"])
    fig, ax = plt.subplots(figsize=(7, 3.5))
    bars = ax.bar(keys, vals, color="#286f8e")
    ax.set_ylim(0, 1); ax.set_ylabel("Score"); ax.set_title("Held-out test performance")
    ax.bar_label(bars, fmt="%.3f", padding=2); ax.grid(axis="y", alpha=.25)
    fig.tight_layout()
    return fig
