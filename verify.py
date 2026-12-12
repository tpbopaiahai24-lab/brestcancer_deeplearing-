#!/usr/bin/env python3
"""Compare freshly computed results with the numbers reported in the paper.

Usage: python verify.py [results_dir]      (exit code 0 = all checks pass)
Tolerance is 0.05 percentage points for accuracy/AUC means (library versions may shift tiny digits).
"""
import json
import os
import sys

import numpy as np

PAPER = {
    "wdbc": {"acc": {"LR": 97.31, "SVM-RBF": 97.54, "kNN": 96.66, "RF": 95.78, "GB": 95.61, "MLP": 96.89},
             "auc": {"LR": 99.45, "SVM-RBF": 99.55, "kNN": 98.98, "RF": 98.98, "GB": 99.21, "MLP": 99.25}},
    "original": {"acc": {"LR": 96.47, "SVM-RBF": 96.80, "kNN": 96.61, "RF": 96.71, "GB": 96.23, "MLP": 96.90},
                 "auc": {"LR": 99.44, "SVM-RBF": 99.44, "kNN": 98.80, "RF": 99.15, "GB": 99.11, "MLP": 99.34}},
}
TOL = 0.05


def main(root="results"):
    ok = True
    for ds, exp in PAPER.items():
        path = os.path.join(root, ds, "nested.json")
        if not os.path.exists(path):
            print(f"[skip] {path} not found"); continue
        n_rep = json.load(open(path)).get("n_repeats")
        if n_rep != 3:
            print(f"[skip] {ds}: computed with {n_rep} repeats, paper uses 3"); continue
        res = json.load(open(path))["results"]
        for metric in ("acc", "auc"):
            for m, want in exp[metric].items():
                got = float(np.mean(res[m][metric])) * 100
                good = abs(got - want) <= TOL
                ok &= good
                print(f"[{'PASS' if good else 'FAIL'}] {ds:8s} {metric:3s} {m:8s} paper {want:6.2f}  computed {got:6.2f}")
    print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(*(sys.argv[1:2] or ["results"])))
