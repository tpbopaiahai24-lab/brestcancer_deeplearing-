#!/usr/bin/env python3
"""Command-line runner.

Examples
  python run_all.py --dataset wdbc --stage all
  python run_all.py --dataset original --stage nested
  python run_all.py --dataset wdbc --stage learning --time-budget 240   # resumable
  python run_all.py --dataset wdbc --stage all --quick                  # fast smoke test

Stages: nested | analyses | learning | figures | report | all
Results are written to results/<dataset>/ (JSON, tables.md, figures/).
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wdbc import studies                       # noqa: E402
from wdbc.data import DEFAULT_DATA_DIR, get_dataset   # noqa: E402
from wdbc.figures import make_figures           # noqa: E402
from wdbc.report import build_report            # noqa: E402


def dump(obj, path):
    def conv(o):
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))
    with open(path, "w") as f:
        json.dump(obj, f, default=conv)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=["wdbc", "original"], required=True)
    ap.add_argument("--stage", choices=["nested", "analyses", "learning", "figures", "report", "all"], default="all")
    ap.add_argument("--out", default="results")
    ap.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    ap.add_argument("--repeats", type=int, default=3, help="outer CV repeats (5 folds each)")
    ap.add_argument("--lc-repeats", type=int, default=30, help="random splits for learning curves")
    ap.add_argument("--time-budget", type=float, default=None, help="seconds; learning stage stops cleanly and can be resumed")
    ap.add_argument("--quick", action="store_true", help="1 outer repeat and 3 learning-curve splits (smoke test)")
    args = ap.parse_args(argv)
    if args.quick:
        args.repeats, args.lc_repeats = 1, 3

    ds = get_dataset(args.dataset, args.data_dir)
    d = os.path.join(args.out, args.dataset)
    os.makedirs(d, exist_ok=True)
    splits = ds.outer_splits(n_repeats=args.repeats)
    stages = ["nested", "analyses", "learning", "figures", "report"] if args.stage == "all" else [args.stage]
    print(f"dataset={ds.name} samples={ds.n_samples} features={ds.X.shape[1]} malignant={int(ds.y.sum())} "
          f"grouped={ds.grouped} outer folds={len(splits)}")
    t0 = time.time()
    if "nested" in stages:
        res, oof = studies.nested_cv(ds, splits)
        dump({"results": res, "n_repeats": args.repeats}, os.path.join(d, "nested.json"))
        np.savez_compressed(os.path.join(d, "oof.npz"), **oof)
    if "analyses" in stages:
        print("  scaling / top-k / threshold / coefficients ...", flush=True)
        dump({"scaling": studies.scaling_ablation(ds, splits), "topk": studies.topk_ablation(ds, splits),
              "threshold": studies.threshold_study(ds, splits),
              "coefficients": studies.coefficient_stability(ds, splits)}, os.path.join(d, "analyses.json"))
    if "learning" in stages:
        lpath = os.path.join(d, "learning.json")
        state = None
        if os.path.exists(lpath):
            with open(lpath) as f:
                state = json.load(f)
            if state["done"] >= args.lc_repeats:
                print(f"  learning curves already complete ({state['done']} splits)")
            else:
                print(f"  resuming learning curves from split {state['done']}")
        if state is None or state["done"] < args.lc_repeats:
            state = studies.learning_curves(ds, args.lc_repeats, state, args.time_budget,
                                            on_progress=lambda i, n, t: print(f"    split {i}/{n} ({t:.0f}s)", flush=True) if i % 5 == 0 else None)
            dump(state, lpath)
            if state["done"] < args.lc_repeats:
                print(f"  stopped at {state['done']}/{args.lc_repeats} splits (time budget); rerun the same command to continue")
    if "figures" in stages:
        print("  figures:", ", ".join(make_figures(args.out, args.dataset, ds.y)))
    if "report" in stages:
        build_report(args.out, args.dataset)
        print(f"  wrote {os.path.join(d, 'tables.md')}")
    print(f"finished in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
