"""Safe loading and patient-level splitting for image ZIP + manifest datasets."""
from __future__ import annotations

from dataclasses import dataclass
import io
import re
import zipfile
from pathlib import PurePosixPath

import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError
from sklearn.model_selection import StratifiedGroupKFold

REQUIRED_COLUMNS = {"image_path", "patient_id", "label"}
ALLOWED_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


@dataclass
class HistologyDataset:
    manifest: pd.DataFrame
    images: np.ndarray
    class_names: list[str]
    patient_labels: pd.DataFrame


def load_manifest_zip(zip_bytes: bytes, manifest_bytes: bytes, image_size: int = 224,
                      max_images: int = 12000) -> HistologyDataset:
    """Read image_path,patient_id,label CSV and matching images without extracting files."""
    try:
        manifest = pd.read_csv(io.BytesIO(manifest_bytes), dtype={"patient_id": str})
    except Exception as exc:
        raise ValueError(f"Could not read the manifest CSV: {exc}") from exc
    missing = REQUIRED_COLUMNS - set(manifest.columns)
    if missing:
        raise ValueError("Manifest is missing required columns: " + ", ".join(sorted(missing)))
    manifest = manifest[["image_path", "patient_id", "label"]].copy()
    for col in REQUIRED_COLUMNS:
        manifest[col] = manifest[col].astype("string").str.strip()
    if manifest[list(REQUIRED_COLUMNS)].isna().any().any() or (manifest[list(REQUIRED_COLUMNS)] == "").any().any():
        raise ValueError("Manifest values for image_path, patient_id, and label cannot be blank.")
    if len(manifest) < 10:
        raise ValueError("At least 10 labeled images are required for a research split.")
    if len(manifest) > max_images:
        raise ValueError(f"This upload has {len(manifest):,} rows; the limit is {max_images:,} images.")
    manifest["image_path"] = manifest["image_path"].astype(str).str.replace("\\", "/", regex=False)
    if manifest["image_path"].duplicated().any():
        raise ValueError("Each image_path must be unique in the manifest.")
    if manifest["label"].nunique() < 2:
        raise ValueError("At least two diagnostic classes are needed.")
    patients_per_class = manifest.groupby("label")["patient_id"].nunique()
    if (patients_per_class < 5).any():
        raise ValueError("Each class needs images from at least 5 distinct patients for train/validation/test splits.")
    try:
        archive = zipfile.ZipFile(io.BytesIO(zip_bytes))
    except (zipfile.BadZipFile, OSError) as exc:
        raise ValueError("The image archive is not a valid ZIP file.") from exc
    with archive:
        total_size = sum(item.file_size for item in archive.infolist())
        if total_size > 1_500_000_000:
            raise ValueError("Uncompressed ZIP size exceeds the 1.5 GB safety limit.")
        names = {}
        for item in archive.infolist():
            if item.is_dir():
                continue
            path = PurePosixPath(item.filename)
            if path.is_absolute() or ".." in path.parts:
                raise ValueError("The ZIP contains an unsafe file path and was rejected.")
            names[str(path)] = item
        arrays = []
        good_rows = []
        for row in manifest.itertuples(index=False):
            path = PurePosixPath(row.image_path)
            if path.is_absolute() or ".." in path.parts or path.suffix.lower() not in ALLOWED_SUFFIXES:
                raise ValueError(f"Unsupported or unsafe image path: {row.image_path}")
            item = names.get(str(path))
            if item is None:
                raise ValueError(f"Image listed in manifest was not found in ZIP: {row.image_path}")
            try:
                with archive.open(item) as f:
                    with Image.open(f) as image:
                        image = image.convert("RGB").resize((image_size, image_size), Image.Resampling.BILINEAR)
                        arrays.append(np.asarray(image, dtype=np.uint8))
                good_rows.append(row)
            except (UnidentifiedImageError, OSError, ValueError) as exc:
                raise ValueError(f"Could not decode image {row.image_path}: {exc}") from exc
    manifest = pd.DataFrame(good_rows, columns=["image_path", "patient_id", "label"])
    # Avoid silent patient-level target conflicts: a patient is assigned one label.
    if manifest.groupby("patient_id")["label"].nunique().gt(1).any():
        raise ValueError("Each patient must have one consistent label in this classification task.")
    classes = sorted(manifest["label"].unique().tolist())
    manifest["label_index"] = pd.Categorical(manifest["label"], categories=classes).codes
    patient_labels = manifest.groupby("patient_id", as_index=False).agg(label=("label_index", "first"))
    return HistologyDataset(manifest.reset_index(drop=True), np.stack(arrays), classes, patient_labels)


def patient_grouped_split(dataset: HistologyDataset, seed: int = 42):
    """Return disjoint image indices for train/validation/test, grouped by patient."""
    frame = dataset.manifest
    y, groups = frame["label_index"].to_numpy(), frame["patient_id"].to_numpy()
    # Patient-level labels and groups are consistent, so stratified group folds prevent
    # images from one patient crossing a boundary.
    first = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    trainval_idx, test_idx = next(first.split(np.zeros(len(frame)), y, groups))
    second = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=seed + 1)
    train_sub, val_sub = next(second.split(np.zeros(len(trainval_idx)), y[trainval_idx], groups[trainval_idx]))
    train_idx, val_idx = trainval_idx[train_sub], trainval_idx[val_sub]
    for name, idx in (("train", train_idx), ("validation", val_idx), ("test", test_idx)):
        present = set(y[idx])
        if len(present) != len(dataset.class_names):
            raise ValueError(f"The patient-grouped {name} split is missing one or more classes. Add more patients per class or change the seed.")
    patient_sets = [set(groups[idx]) for idx in (train_idx, val_idx, test_idx)]
    if (patient_sets[0] & patient_sets[1]) or (patient_sets[0] & patient_sets[2]) or (patient_sets[1] & patient_sets[2]):
        raise RuntimeError("Internal split error: a patient crossed dataset partitions.")
    return {"train": train_idx, "validation": val_idx, "test": test_idx}
