"""Turn saved results into Markdown tables that mirror the paper's tables."""
from __future__ import annotations

import json
import os
from typing import Dict

import numpy as np

from .evaluate import (corrected_ci, friedman, pairwise_tests, ranks_by_mean)
from .models import MODEL_NAMES
from .studies import rank_stability, pairwise_win_rates


def _load(path):
    with open(path) as f:
        return json.load(f)


def _ms(v, scale=100.0, nd=2):
    return f"{np.mean(v) * scale:.{nd}f} ± {np.std(v, ddof=1) * scale:.{nd}f}"


def build_report(outdir: str, dataset: str) -> str:
    d = os.path.join(outdir, dataset)
    lines = [f"# Results for dataset `{dataset}`\n"]
    nested_path = os.path.join(d, "nested.json")
    if os.path.exists(nested_path):
        res = _load(nested_path)["results"]
        lines += ["## Nested cross-validation (mean ± std over outer folds, %; Brier is not scaled)\n",
                  "| Model | Accuracy | ROC-AUC | Sensitivity | Specificity | F1 | Brier | s/fold |",
                  "|---|---|---|---|---|---|---|---|"]
        for m, r in res.items():
            lines.append(f"| {m} | {_ms(r['acc'])} | {_ms(r['auc'])} | {_ms(r['sens'])} | {_ms(r['spec'])} | "
                         f"{_ms(r['f1'])} | {np.mean(r['brier']):.4f} | {np.mean(r['time']):.2f} |")
        k = len(res["LR"]["acc"])
        lines += ["", "### Corrected 95% confidence intervals for mean accuracy (%)\n", "| Model | Mean | 95% CI |", "|---|---|---|"]
        for m, r in res.items():
            lo, hi = corrected_ci(r["acc"])
            lines.append(f"| {m} | {np.mean(r['acc']) * 100:.2f} | {lo * 100:.2f} to {hi * 100:.2f} |")
        lines += ["", f"### Pairwise corrected resampled t-tests ({k} outer folds; Holm-adjusted across 15 pairs)\n"]
        for metric in ("acc", "auc"):
            rows = pairwise_tests(res, metric)
            n_sig = sum(r["p"] < 0.05 for r in rows)
            n_holm = sum(r["p_holm"] < 0.05 for r in rows)
            lines += [f"**{metric}**: {n_sig} of 15 pairs have raw p < 0.05, {n_holm} survive Holm correction.\n",
                      "| Pair | Mean diff (points) | t | p | p (Holm) |", "|---|---|---|---|---|"]
            for r in sorted(rows, key=lambda r: r["p"])[:6]:
                lines.append(f"| {r['a']} vs {r['b']} | {r['diff'] * 100:+.2f} | {r['t']:.2f} | {r['p']:.3f} | {r['p_holm']:.3f} |")
            st, p = friedman(res, metric)
            lines.append(f"\nFriedman test over folds: chi2 = {st:.2f}, p = {p:.3f}\n")
        rk = ranks_by_mean(res, "acc")
        lines.append("Accuracy ranking: " + " > ".join(sorted(rk, key=rk.get)) + "\n")
    ana = os.path.join(d, "analyses.json")
    if os.path.exists(ana):
        a = _load(ana)
        lines += ["## Standardisation ablation (accuracy %, default hyperparameters)\n", "| Model | Scaled | Raw | Loss |", "|---|---|---|---|"]
        for m, r in a["scaling"].items():
            lines.append(f"| {m} | {r['scaled']:.2f} | {r['raw']:.2f} | {r['loss']:.2f} |")
        lines += ["", "## Top-k feature ablation (logistic regression)\n", "| k | Accuracy % | AUC % |", "|---|---|---|"]
        for k, r in a["topk"].items():
            lines.append(f"| {k} | {r['acc_mean']:.2f} ± {r['acc_std']:.2f} | {r['auc_mean']:.2f} |")
        lines += ["", "## Sensitivity-targeted threshold (fixed hyperparameters, %)\n",
                  "| Model | Threshold | Sensitivity | Specificity | Accuracy |", "|---|---|---|---|---|"]
        for m, r in a["threshold"].items():
            for lab in ("0.5", "targeted"):
                x = r[lab]
                lines.append(f"| {m} | {lab} | {x['sens_mean']:.2f} ± {x['sens_std']:.2f} | "
                             f"{x['spec_mean']:.2f} ± {x['spec_std']:.2f} | {x['acc_mean']:.2f} ± {x['acc_std']:.2f} |")
        c = a["coefficients"]
        lines += ["", f"## Logistic-regression coefficient stability ({c['n_folds']} folds)\n",
                  f"| Feature | Mean coef | Same sign | In top {c['top_n']} |", "|---|---|---|---|"]
        for r in c["features"][:10]:
            lines.append(f"| {r['feature']} | {r['mean']:.2f} ± {r['std']:.2f} | {r['same_sign_folds']}/{c['n_folds']} | {r['top_n_folds']}/{c['n_folds']} |")
    lc = os.path.join(d, "learning.json")
    if os.path.exists(lc):
        s = _load(lc)
        keys = list(next(iter(s["acc"].values())))
        lines += ["", f"## Learning curves: mean accuracy % ({s['done']} random splits, fixed hyperparameters)\n",
                  "| Model | " + " | ".join(keys) + " |", "|---|" + "---|" * len(keys)]
        for m, r in s["acc"].items():
            lines.append(f"| {m} | " + " | ".join(f"{np.mean(r[k]) * 100:.2f}" for k in keys) + " |")
        for key in (keys[1], keys[-1]):
            bs = rank_stability(s, key)
            lines.append(f"\nShare of splits where each model is most accurate (ties count for all), size `{key}`: " +
                         ", ".join(f"{m} {v * 100:.0f}%" for m, v in sorted(bs.items(), key=lambda x: -x[1])))
        w = pairwise_win_rates(s, "SVM-RBF", "LR", keys[-1])
        lines.append(f"\nAt full size SVM beats LR in {w['a_wins'] * 100:.0f}% of splits, ties in {w['tie'] * 100:.0f}%, loses in {w['b_wins'] * 100:.0f}%.")
    text = "\n".join(lines) + "\n"
    with open(os.path.join(d, "tables.md"), "w") as f:
        f.write(text)
    return text
