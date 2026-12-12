"""The experiments. Each function returns plain-Python results that can be saved as JSON."""
from __future__ import annotations

import time
import warnings
from collections import Counter
from typing import Callable, Dict, List, Optional

import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, cross_val_predict
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .data import Dataset, Split
from .evaluate import METRICS, fold_metrics
from .models import fixed_models, tuned_models

warnings.filterwarnings("ignore")


def _fit_groups(ds: Dataset, tr: np.ndarray):
    return {"groups": ds.groups[tr]} if ds.grouped else {}


# ---------------------------------------------------------------- nested CV
def nested_cv(ds: Dataset, splits: List[Split], n_folds: int = 5, log: Callable = print):
    """Outer repeated CV, inner 3-fold grid search on ROC-AUC, threshold 0.5.

    Returns (results, oof) where results[model][metric] is a list over outer folds and
    oof[model] is an array [repeat, sample] of out-of-fold probabilities.
    """
    n_rep = len(splits) // n_folds
    res: Dict[str, Dict[str, list]] = {}
    oof: Dict[str, np.ndarray] = {}
    t0 = time.time()
    for name, (est, grid) in tuned_models().items():
        res[name] = {k: [] for k in METRICS + ["time"]}
        oof[name] = np.full((n_rep, ds.n_samples), np.nan)
        best_params = []
        for i, (tr, te) in enumerate(splits):
            t = time.time()
            gs = GridSearchCV(est, grid, cv=ds.inner_cv(3, 0), scoring="roc_auc")
            gs.fit(ds.X[tr], ds.y[tr], **_fit_groups(ds, tr))
            p = gs.predict_proba(ds.X[te])[:, 1]
            for k, v in fold_metrics(ds.y[te], p).items():
                res[name][k].append(v)
            res[name]["time"].append(time.time() - t)
            oof[name][i // n_folds, te] = p
            best_params.append({k.split("__")[-1]: (list(v) if isinstance(v, tuple) else v)
                                for k, v in gs.best_params_.items()})
        res[name]["best_params"] = best_params
        log(f"  nested CV {name:8s} done  ({time.time() - t0:5.0f}s)")
    return res, oof


# ---------------------------------------------------------------- ablations
def scaling_ablation(ds: Dataset, splits: List[Split]):
    """Mean accuracy (%) with and without standardisation, default hyperparameters."""
    makers = {"LR": lambda: LogisticRegression(max_iter=20000), "SVM": lambda: SVC(),
              "kNN": lambda: KNeighborsClassifier()}
    out = {}
    for name, mk in makers.items():
        row = {}
        for scale in (True, False):
            accs = []
            for tr, te in splits:
                steps = [SimpleImputer(strategy="median")] + ([StandardScaler()] if scale else [])
                p = make_pipeline(*steps, mk()).fit(ds.X[tr], ds.y[tr])
                accs.append((p.predict(ds.X[te]) == ds.y[te]).mean())
            row["scaled" if scale else "raw"] = float(np.mean(accs) * 100)
        row["loss"] = row["scaled"] - row["raw"]
        out[name] = row
    return out


def topk_ablation(ds: Dataset, splits: List[Split], ks=(3, 5, 10, 15, 20, 30)):
    """Logistic regression on the top-k ANOVA-F features; selection is redone inside every fold."""
    ks = sorted({k for k in ks if k <= ds.X.shape[1]} | {ds.X.shape[1]})
    out = {}
    for k in ks:
        accs, aucs = [], []
        for tr, te in splits:
            p = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                              SelectKBest(f_classif, k=k), LogisticRegression(max_iter=5000))
            p.fit(ds.X[tr], ds.y[tr])
            m = fold_metrics(ds.y[te], p.predict_proba(ds.X[te])[:, 1])
            accs.append(m["acc"]); aucs.append(m["auc"])
        out[str(k)] = {"acc_mean": float(np.mean(accs) * 100), "acc_std": float(np.std(accs, ddof=1) * 100),
                       "auc_mean": float(np.mean(aucs) * 100)}
    return out


# ---------------------------------------------------------------- screening threshold
def threshold_study(ds: Dataset, splits: List[Split], target_sens: float = 0.98):
    """Compare thr=0.5 with a threshold (<= 0.5) chosen on inner out-of-fold training predictions
    to reach `target_sens` sensitivity. Hyperparameters fixed to isolate the threshold effect."""
    out = {}
    for name in ("LR", "SVM-RBF"):
        est = fixed_models()[name]()
        rec = {"0.5": [], "targeted": []}
        thr_used = []
        for tr, te in splits:
            oof = cross_val_predict(est, ds.X[tr], ds.y[tr], cv=ds.inner_cv(5, 0), method="predict_proba",
                                    **_fit_groups(ds, tr))[:, 1]
            pos = ds.y[tr] == 1
            cands = np.sort(np.unique(np.r_[oof, 0.5]))[::-1]
            ok = [t for t in cands if ((oof >= t) & pos).sum() / pos.sum() >= target_sens]
            thr = min(ok[0] if ok else 0.5, 0.5)
            thr_used.append(float(thr))
            est.fit(ds.X[tr], ds.y[tr])
            p = est.predict_proba(ds.X[te])[:, 1]
            for lab, th in (("0.5", 0.5), ("targeted", thr)):
                m = fold_metrics(ds.y[te], p, th)
                rec[lab].append([m["sens"], m["spec"], m["acc"]])
        out[name] = {}
        for lab, arr in rec.items():
            a = np.array(arr) * 100
            out[name][lab] = {"sens_mean": a[:, 0].mean(), "sens_std": a[:, 0].std(ddof=1),
                              "spec_mean": a[:, 1].mean(), "spec_std": a[:, 1].std(ddof=1),
                              "acc_mean": a[:, 2].mean(), "acc_std": a[:, 2].std(ddof=1)}
            out[name][lab] = {k: float(v) for k, v in out[name][lab].items()}
        out[name]["median_threshold"] = float(np.median(thr_used))
    return out


# ---------------------------------------------------------------- coefficient stability
def coefficient_stability(ds: Dataset, splits: List[Split]):
    cnt: Counter = Counter()
    coefs = []
    for tr, te in splits:
        p = fixed_models()["LR"]().fit(ds.X[tr], ds.y[tr])
        c = p[-1].coef_[0]
        coefs.append(c)
        for i in np.argsort(-np.abs(c))[:ds.coef_top_n]:
            cnt[ds.feature_names[i]] += 1
    C = np.array(coefs)
    rows = []
    for i in np.argsort(-np.abs(C.mean(0))):
        rows.append({"feature": ds.feature_names[i], "mean": float(C[:, i].mean()),
                     "std": float(C[:, i].std(ddof=1)),
                     "same_sign_folds": int((np.sign(C[:, i]) == np.sign(C[:, i].mean())).sum()),
                     "top_n_folds": int(cnt[ds.feature_names[i]])})
    return {"n_folds": len(splits), "top_n": ds.coef_top_n, "features": rows}


# ---------------------------------------------------------------- learning curves
LC_SIZES = [30, 60, 120, 240, None]       # None = all training rows of the split


def _key(size) -> str:
    return "full" if size is None else str(size)


def learning_curves(ds: Dataset, repeats: int = 30, state: Optional[dict] = None,
                    time_budget: Optional[float] = None, on_progress: Optional[Callable] = None):
    """Random 80/20 splits; models trained on stratified subsets. Resumable: pass back `state`.
    Stops cleanly when `time_budget` seconds have elapsed (state['done'] tells how far it got)."""
    names = list(fixed_models())
    if state is None:
        state = {"done": 0, "acc": {m: {_key(s): [] for s in LC_SIZES} for m in names},
                 "auc": {m: {_key(s): [] for s in LC_SIZES} for m in names}, "train_full": []}
    splits = ds.holdout_splits(repeats)
    t0 = time.time()
    for r in range(state["done"], repeats):
        if time_budget is not None and time.time() - t0 > time_budget:
            break
        tr, te = splits[r]
        state["train_full"].append(int(len(tr)))
        for size in LC_SIZES:
            idx = ds.subsample(tr, size, seed=r)
            for m, mk in fixed_models().items():
                pr = mk().fit(ds.X[idx], ds.y[idx]).predict_proba(ds.X[te])[:, 1]
                met = fold_metrics(ds.y[te], pr)
                state["acc"][m][_key(size)].append(met["acc"])
                state["auc"][m][_key(size)].append(met["auc"])
        state["done"] = r + 1
        if on_progress:
            on_progress(state["done"], repeats, time.time() - t0)
    return state


def rank_stability(state: dict, size_key: str):
    names = list(state["acc"])
    A = np.array([state["acc"][m][size_key] for m in names])
    best = {m: float(np.mean(A[i] == A.max(0))) for i, m in enumerate(names)}
    return best


def pairwise_win_rates(state: dict, a: str, b: str, size_key: str):
    x, y = np.array(state["acc"][a][size_key]), np.array(state["acc"][b][size_key])
    return {"a_wins": float(np.mean(x > y)), "tie": float(np.mean(x == y)), "b_wins": float(np.mean(y > x))}
