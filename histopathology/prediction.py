"""Safe image loading for inference ZIP archives."""
from __future__ import annotations
import io
import zipfile
from pathlib import PurePosixPath
import numpy as np
import pandas as pd
from PIL import Image
from .data import ALLOWED_SUFFIXES


def load_prediction_zip(zip_bytes: bytes, manifest_bytes: bytes, image_size=128, max_images=2000):
    try:
        frame = pd.read_csv(io.BytesIO(manifest_bytes), dtype=str)
    except Exception as exc:
        raise ValueError(f"Could not read the prediction manifest CSV: {exc}") from exc
    if "image_path" not in frame or frame["image_path"].isna().any():
        raise ValueError("Prediction manifest must contain a non-empty image_path column.")
    if len(frame) == 0 or len(frame) > max_images:
        raise ValueError(f"Prediction manifest must have between 1 and {max_images:,} image rows.")
    if "patient_id" not in frame:
        frame["patient_id"] = [f"image-{i+1}" for i in range(len(frame))]
    frame["patient_id"] = frame["patient_id"].fillna("").str.strip()
    frame.loc[frame["patient_id"] == "", "patient_id"] = [f"image-{i+1}" for i, value in enumerate(frame.loc[frame["patient_id"] == "", "patient_id"])]
    frame["image_path"] = frame["image_path"].astype(str).str.replace("\\", "/", regex=False)
    try:
        archive = zipfile.ZipFile(io.BytesIO(zip_bytes))
    except Exception as exc:
        raise ValueError("Image archive is not a valid ZIP file.") from exc
    images = []
    with archive:
        names = {item.filename: item for item in archive.infolist() if not item.is_dir()}
        for value in frame["image_path"]:
            path = PurePosixPath(value)
            if path.is_absolute() or ".." in path.parts or path.suffix.lower() not in ALLOWED_SUFFIXES:
                raise ValueError(f"Unsupported or unsafe image path: {value}")
            if str(path) not in names:
                raise ValueError(f"Image listed in manifest was not found in ZIP: {value}")
            try:
                with archive.open(names[str(path)]) as f, Image.open(f) as image:
                    images.append(np.asarray(image.convert("RGB").resize((image_size, image_size)), dtype=np.uint8))
            except Exception as exc:
                raise ValueError(f"Could not decode image {value}: {exc}") from exc
    frame["image_index"] = np.arange(len(frame))
    return frame, np.stack(images)
