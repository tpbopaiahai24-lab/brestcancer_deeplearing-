"""Metrics and statistics."""
from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np
from scipy import stats
from sklearn.metrics import brier_score_loss, confusion_matrix, roc_auc_score

METRICS = ["acc", "auc", "sens", "spec", "f1", "brier"]


def fold_metrics(y: np.ndarray, p: np.ndarray, thr: float = 0.5) -> Dict[str, float]:
    """Metrics for one test fold; positive class = malignant."""
    yh = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yh, labels=[0, 1]).ravel()
    return {
        "acc": (tp + tn) / len(y),
        "auc": roc_auc_score(y, p),
        "sens": tp / (tp + fn) if tp + fn else float("nan"),
        "spec": tn / (tn + fp) if tn + fp else float("nan"),
        "f1": 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else float("nan"),
        "brier": brier_score_loss(y, p),
    }


def corrected_ttest(a: Sequence[float], b: Sequence[float], test_train_ratio: float = 0.25):
    """Nadeau-Bengio corrected resampled paired t-test. Returns (mean diff, t, two-sided p)."""
    d = np.asarray(a, float) - np.asarray(b, float)
    k = len(d)
    var = d.var(ddof=1)
    if var == 0:
        return float(d.mean()), 0.0, 1.0
    t = d.mean() / np.sqrt((1.0 / k + test_train_ratio) * var)
    return float(d.mean()), float(t), float(2 * stats.t.sf(abs(t), k - 1))


def corrected_ci(a: Sequence[float], test_train_ratio: float = 0.25, level: float = 0.95):
    a = np.asarray(a, float)
    k = len(a)
    se = np.sqrt((1.0 / k + test_train_ratio) * a.var(ddof=1))
    tc = stats.t.ppf(0.5 + level / 2, k - 1)
    return float(a.mean() - tc * se), float(a.mean() + tc * se)


def holm_adjust(pvals: Sequence[float]) -> List[float]:
    """Holm-Bonferroni adjusted p-values, returned in the input order."""
    p = np.asarray(pvals, float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[idx]))
        adj[idx] = running
    return adj.tolist()


def pairwise_tests(res: Dict[str, Dict[str, List[float]]], metric: str, test_train_ratio: float = 0.25):
    names = list(res)
    rows = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            dm, t, p = corrected_ttest(res[names[i]][metric], res[names[j]][metric], test_train_ratio)
            rows.append({"a": names[i], "b": names[j], "diff": dm, "t": t, "p": p})
    adj = holm_adjust([r["p"] for r in rows])
    for r, q in zip(rows, adj):
        r["p_holm"] = q
    return rows


def friedman(res: Dict[str, Dict[str, List[float]]], metric: str):
    """Friedman test across outer folds (a rank-based omnibus test; folds are not independent)."""
    stat, p = stats.friedmanchisquare(*[res[m][metric] for m in res])
    return float(stat), float(p)


def ranks_by_mean(res, metric: str, higher_is_better: bool = True) -> Dict[str, int]:
    means = {m: float(np.mean(v[metric])) for m, v in res.items()}
    order = sorted(means, key=means.get, reverse=higher_is_better)
    return {m: i + 1 for i, m in enumerate(order)}


def spearman_rho(r1: Dict[str, int], r2: Dict[str, int]) -> float:
    keys = list(r1)
    return float(stats.spearmanr([r1[k] for k in keys], [r2[k] for k in keys])[0])
