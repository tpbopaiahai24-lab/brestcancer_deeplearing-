"""Dataset loading and split generation.

Both datasets use label 1 = malignant (positive class).

* ``wdbc``     - Wisconsin Diagnostic Breast Cancer (569 patients, 30 computed nucleus features),
                 bundled with scikit-learn. One row per patient.
* ``original`` - UCI Breast Cancer Wisconsin (Original) (699 rows, 9 cytologist-scored features).
                 Several rows share a sample code, so all splits are grouped by sample code.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import (RepeatedStratifiedKFold, StratifiedGroupKFold,
                                     StratifiedKFold, StratifiedShuffleSplit,
                                     train_test_split)

ORIGINAL_COLUMNS = ["id", "clump_thickness", "cell_size_uniformity", "cell_shape_uniformity",
                    "marginal_adhesion", "epithelial_cell_size", "bare_nuclei", "bland_chromatin",
                    "normal_nucleoli", "mitoses", "class"]
DEFAULT_DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")

Split = Tuple[np.ndarray, np.ndarray]


@dataclass
class Dataset:
    name: str
    X: np.ndarray
    y: np.ndarray
    feature_names: List[str]
    groups: Optional[np.ndarray] = None
    coef_top_n: int = 5          # how many top coefficients to count per fold

    @property
    def n_samples(self) -> int:
        return len(self.y)

    @property
    def grouped(self) -> bool:
        return self.groups is not None

    def group_of(self, idx: np.ndarray):
        return None if self.groups is None else self.groups[idx]

    # ------------------------------------------------------------------ splits
    def outer_splits(self, n_repeats: int = 3, n_folds: int = 5, seed: int = 42) -> List[Split]:
        """Stratified (and, if grouped, group-aware) repeated k-fold; repeat r is contiguous."""
        if not self.grouped:
            cv = RepeatedStratifiedKFold(n_splits=n_folds, n_repeats=n_repeats, random_state=seed)
            return list(cv.split(self.X, self.y))
        out: List[Split] = []
        for r in range(n_repeats):
            cv = StratifiedGroupKFold(n_folds, shuffle=True, random_state=seed + r)
            out.extend(cv.split(self.X, self.y, self.groups))
        return out

    def inner_cv(self, n_folds: int, seed: int = 0):
        if not self.grouped:
            return StratifiedKFold(n_folds, shuffle=True, random_state=seed)
        return StratifiedGroupKFold(n_folds, shuffle=True, random_state=seed)

    def holdout_splits(self, repeats: int) -> List[Split]:
        """Random 80/20 splits used for the learning-curve study."""
        if not self.grouped:
            sss = StratifiedShuffleSplit(n_splits=repeats, test_size=0.2, random_state=7)
            return list(sss.split(self.X, self.y))
        out = []
        for r in range(repeats):
            cv = StratifiedGroupKFold(5, shuffle=True, random_state=100 + r)
            out.append(next(iter(cv.split(self.X, self.y, self.groups))))
        return out

    def subsample(self, train_idx: np.ndarray, size: Optional[int], seed: int) -> np.ndarray:
        if size is None or size >= len(train_idx):
            return train_idx
        return train_test_split(train_idx, train_size=size, stratify=self.y[train_idx],
                                random_state=seed)[0]


def load_wdbc() -> Dataset:
    bunch = load_breast_cancer()
    y = 1 - bunch.target                      # sklearn codes malignant as 0; flip so malignant = 1
    return Dataset("wdbc", bunch.data.astype(float), y.astype(int), list(bunch.feature_names),
                   groups=None, coef_top_n=5)


def load_original(data_dir: str = DEFAULT_DATA_DIR) -> Dataset:
    path = os.path.join(data_dir, "breast-cancer-wisconsin.data")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found. Download breast-cancer-wisconsin.data from the UCI "
                                "repository and place it in the data/ folder.")
    df = pd.read_csv(path, header=None, names=ORIGINAL_COLUMNS, na_values="?")
    X = df[ORIGINAL_COLUMNS[1:10]].values.astype(float)
    y = (df["class"].values == 4).astype(int)      # 2 = benign, 4 = malignant
    return Dataset("original", X, y, ORIGINAL_COLUMNS[1:10], groups=df["id"].values, coef_top_n=3)


def get_dataset(name: str, data_dir: str = DEFAULT_DATA_DIR) -> Dataset:
    if name == "wdbc":
        return load_wdbc()
    if name == "original":
        return load_original(data_dir)
    raise ValueError(f"unknown dataset {name!r}; choose 'wdbc' or 'original'")
