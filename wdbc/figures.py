"""Publication-style figures (PNG, 300 dpi) from the saved results."""
from __future__ import annotations

import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve
from sklearn.metrics import roc_curve, roc_auc_score

from .models import MODEL_NAMES

COLORS = {"LR": "#1f77b4", "SVM-RBF": "#d62728", "kNN": "#2ca02c", "RF": "#9467bd", "GB": "#8c564b", "MLP": "#ff7f0e"}
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.25, "figure.dpi": 120})


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def make_figures(outdir: str, dataset: str, y: np.ndarray):
    d = os.path.join(outdir, dataset)
    fdir = os.path.join(d, "figures")
    os.makedirs(fdir, exist_ok=True)
    made = []
    npath = os.path.join(d, "nested.json")
    if os.path.exists(npath):
        with open(npath) as f:
            res = json.load(f)["results"]
        names = list(res)
        # 1. per-fold accuracy and AUC
        fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.1))
        for a, metric, title in zip(ax, ("acc", "auc"), ("Accuracy", "ROC-AUC")):
            data = [np.array(res[m][metric]) * 100 for m in names]
            try:                                    # matplotlib >= 3.9 renamed `labels` to `tick_labels`
                bp = a.boxplot(data, tick_labels=names, patch_artist=True, showmeans=True)
            except TypeError:
                bp = a.boxplot(data, labels=names, patch_artist=True, showmeans=True)
            for patch, m in zip(bp["boxes"], names):
                patch.set_facecolor(COLORS[m]); patch.set_alpha(0.55)
            a.set_ylabel(f"{title} per outer fold (%)")
            a.tick_params(axis="x", rotation=30)
        _save(fig, os.path.join(fdir, "fig_fold_distribution.png")); made.append("fig_fold_distribution.png")
        # 2. ROC and 3. calibration from out-of-fold probabilities
        opath = os.path.join(d, "oof.npz")
        if os.path.exists(opath):
            oof = np.load(opath)
            fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.4))
            for m in names:
                P = oof[m]
                p = P.reshape(-1); yy = np.tile(y, P.shape[0])
                fpr, tpr, _ = roc_curve(yy, p)
                for a in ax:
                    a.plot(fpr, tpr, color=COLORS[m], lw=1.4, label=f"{m} (AUC {roc_auc_score(yy, p):.3f})")
            ax[0].plot([0, 1], [0, 1], "k:", lw=0.8)
            ax[0].set_xlabel("False positive rate"); ax[0].set_ylabel("True positive rate"); ax[0].set_title("ROC (pooled out-of-fold)")
            ax[1].set_xlim(0, 0.12); ax[1].set_ylim(0.85, 1.005); ax[1].set_title("ROC, zoomed")
            ax[1].set_xlabel("False positive rate")
            ax[0].legend(loc="lower right", fontsize=7)
            _save(fig, os.path.join(fdir, "fig_roc.png")); made.append("fig_roc.png")
            fig, ax = plt.subplots(figsize=(3.8, 3.6))
            for m in names:
                P = oof[m]; p = P.reshape(-1); yy = np.tile(y, P.shape[0])
                frac, mean_p = calibration_curve(yy, p, n_bins=8, strategy="quantile")
                ax.plot(mean_p, frac, "o-", ms=3, lw=1.1, color=COLORS[m], label=m)
            ax.plot([0, 1], [0, 1], "k:", lw=0.8)
            ax.set_xlabel("Mean predicted probability"); ax.set_ylabel("Observed fraction malignant")
            ax.set_title("Calibration (pooled out-of-fold)"); ax.legend(fontsize=7)
            _save(fig, os.path.join(fdir, "fig_calibration.png")); made.append("fig_calibration.png")
    lpath = os.path.join(d, "learning.json")
    if os.path.exists(lpath):
        with open(lpath) as f:
            s = json.load(f)
        keys = list(next(iter(s["acc"].values())))
        xs = [int(np.mean(s["train_full"])) if k == "full" else int(k) for k in keys]
        fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.2), sharex=True)
        for a, metric, title in zip(ax, ("acc", "auc"), ("Accuracy", "ROC-AUC")):
            for m in s[metric]:
                mu = np.array([np.mean(s[metric][m][k]) for k in keys]) * 100
                se = np.array([np.std(s[metric][m][k], ddof=1) / np.sqrt(len(s[metric][m][k])) for k in keys]) * 100
                a.plot(xs, mu, "o-", ms=3, lw=1.2, color=COLORS[m], label=m)
                a.fill_between(xs, mu - 1.96 * se, mu + 1.96 * se, color=COLORS[m], alpha=0.12)
            a.set_xscale("log"); a.set_xlabel("Training samples"); a.set_ylabel(f"Test {title} (%)")
        ax[0].legend(fontsize=7, loc="lower right")
        _save(fig, os.path.join(fdir, "fig_learning_curves.png")); made.append("fig_learning_curves.png")
    apath = os.path.join(d, "analyses.json")
    if os.path.exists(apath):
        with open(apath) as f:
            a = json.load(f)
        rows = a["coefficients"]["features"][:10][::-1]
        fig, ax = plt.subplots(figsize=(4.6, 3.2))
        ax.barh([r["feature"] for r in rows], [r["mean"] for r in rows], xerr=[r["std"] for r in rows],
                color="#1f77b4", alpha=0.7, capsize=2)
        ax.axvline(0, color="k", lw=0.8); ax.set_xlabel("Standardised LR coefficient (mean ± std over folds)")
        _save(fig, os.path.join(fdir, "fig_lr_coefficients.png")); made.append("fig_lr_coefficients.png")
    return made
