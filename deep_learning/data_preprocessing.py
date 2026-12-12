"""Leakage-safe preprocessing helpers for user supplied tabular data."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline


@dataclass
class PreparedData:
    X_train: np.ndarray
    X_validation: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_validation: np.ndarray
    y_test: np.ndarray
    X_train_validation_raw: pd.DataFrame
    X_test_raw: pd.DataFrame
    y_train_validation: np.ndarray
    preprocessor: ColumnTransformer
    label_encoder: LabelEncoder
    feature_columns: list[str]
    class_names: list[str]
    task: str


def inspect_frame(frame: pd.DataFrame) -> dict:
    """Summarize the input and reject unsupported column types early."""
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError("The CSV has no rows or could not be read as a table.")
    if frame.shape[1] < 2:
        raise ValueError("The dataset needs at least one feature column and one target column.")
    duplicated_rows = int(frame.duplicated().sum())
    numeric, categorical, unsupported = [], [], []
    for col in frame.columns:
        dtype = frame[col].dtype
        if pd.api.types.is_numeric_dtype(dtype):
            numeric.append(col)
        elif (pd.api.types.is_object_dtype(dtype) or pd.api.types.is_string_dtype(dtype)
              or isinstance(dtype, pd.CategoricalDtype) or pd.api.types.is_bool_dtype(dtype)):
            categorical.append(col)
        else:
            unsupported.append(f"{col} ({dtype})")
    if unsupported:
        raise ValueError("Unsupported column types: " + ", ".join(unsupported) + ". Convert them to numbers or categories first.")
    return {"rows": len(frame), "columns": len(frame.columns), "numeric": numeric,
            "categorical": categorical, "missing": frame.isna().sum().to_dict(),
            "duplicate_rows": duplicated_rows}


def select_model_frame(frame: pd.DataFrame, target: str, features: Sequence[str] | None = None):
    """Validate target/features, remove exact duplicate records, and return X/y."""
    if target not in frame.columns:
        raise ValueError(f"Target column {target!r} is not present in the dataset.")
    selected = list(features) if features is not None else [c for c in frame.columns if c != target]
    if target in selected:
        raise ValueError("The target column cannot also be used as an input feature.")
    if not selected:
        raise ValueError("Select at least one input feature.")
    missing_features = [c for c in selected if c not in frame.columns]
    if missing_features:
        raise ValueError("Selected feature columns are missing: " + ", ".join(missing_features))
    clean = frame.loc[:, selected + [target]].copy()
    clean = clean.replace([np.inf, -np.inf], np.nan)
    clean = clean.drop_duplicates()
    clean = clean.dropna(subset=[target])
    if clean.empty:
        raise ValueError("No rows remain after removing duplicates and rows with a missing target.")
    labels = clean[target].astype(str)
    if labels.nunique() < 2:
        raise ValueError("The target must contain at least two classes.")
    X = clean[selected].copy()
    for col in X.columns:
        if pd.api.types.is_numeric_dtype(X[col]):
            X[col] = pd.to_numeric(X[col], errors="coerce")
        else:
            X[col] = X[col].astype("string").fillna("__MISSING__").astype(str)
    return X.reset_index(drop=True), labels.reset_index(drop=True), selected


def make_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    categorical = [c for c in X.columns if c not in numeric]
    transforms = []
    if numeric:
        transforms.append(("numeric", Pipeline([("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                                                  ("scaler", StandardScaler())]), numeric))
    if categorical:
        transforms.append(("categorical", Pipeline([("imputer", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
                                                       ("encoder", OneHotEncoder(handle_unknown="ignore",
                                                                                  sparse_output=False))]), categorical))
    if not transforms:
        raise ValueError("No usable numeric or categorical features were selected.")
    return ColumnTransformer(transforms, remainder="drop", verbose_feature_names_out=False)


def prepare_data(X: pd.DataFrame, labels: pd.Series, test_size: float = 0.2,
                 validation_size: float = 0.2, random_state: int = 42) -> PreparedData:
    """Create stratified splits before fitting any imputer, scaler, or encoder."""
    encoder = LabelEncoder()
    y = encoder.fit_transform(labels.astype(str))
    class_counts = np.bincount(y)
    if class_counts.min() < 3:
        raise ValueError("Each target class needs at least 3 rows for stratified train, validation, and test splits.")
    indices = np.arange(len(y))
    try:
        trainval_idx, test_idx = train_test_split(indices, test_size=test_size, random_state=random_state,
                                                  stratify=y)
        train_idx, val_idx = train_test_split(trainval_idx, test_size=validation_size,
                                               random_state=random_state + 1, stratify=y[trainval_idx])
    except ValueError as exc:
        raise ValueError(f"Cannot create stratified splits with these class counts: {exc}") from exc
    X_fit = X.iloc[train_idx].copy()
    preprocessor = make_preprocessor(X_fit)
    x_train = preprocessor.fit_transform(X_fit).astype("float32")
    x_val = preprocessor.transform(X.iloc[val_idx]).astype("float32")
    x_test = preprocessor.transform(X.iloc[test_idx]).astype("float32")
    task = "binary" if len(class_counts) == 2 else "multiclass"
    return PreparedData(x_train, x_val, x_test, y[train_idx], y[val_idx], y[test_idx],
                        X.iloc[trainval_idx].copy(), X.iloc[test_idx].copy(), y[trainval_idx], preprocessor, encoder,
                        list(X.columns), [str(c) for c in encoder.classes_], task)


def fit_full_training_preprocessor(X_train: pd.DataFrame, X_test: pd.DataFrame):
    """Refit preprocessing on all train/validation rows after epoch selection."""
    preprocessor = make_preprocessor(X_train)
    return (preprocessor.fit_transform(X_train).astype("float32"),
            preprocessor.transform(X_test).astype("float32"), preprocessor)
