"""Unit tests for safe histopathology data loading, patient splits, and evaluation."""
from __future__ import annotations
import io
import sys
import unittest
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from histopathology.data import load_manifest_zip, patient_grouped_split
from histopathology.evaluation import apply_temperature, fit_temperature, evaluate_patient_predictions


def fixture_archive(path_escape=False):
    archive = io.BytesIO()
    rows = []
    with zipfile.ZipFile(archive, "w") as zf:
        for label in ("benign", "malignant"):
            for patient in range(8):
                patient_id = f"{label}-{patient}"
                for tile in range(2):
                    path = f"{patient_id}/tile-{tile}.png"
                    image_bytes = io.BytesIO()
                    Image.new("RGB", (16, 12), (patient * 10, tile * 40, 120)).save(image_bytes, format="PNG")
                    zf.writestr(path, image_bytes.getvalue())
                    rows.append({"image_path": path, "patient_id": patient_id, "label": label})
    csv_bytes = pd.DataFrame(rows).to_csv(index=False).encode()
    if path_escape:
        archive = io.BytesIO()
        rows = []
        with zipfile.ZipFile(archive, "w") as zf:
            for i in range(16):
                path = f"../escape-{i}.png"
                zf.writestr(path, b"bad")
                rows.append({"image_path": path, "patient_id": f"p{i}", "label": "a" if i < 8 else "b"})
        csv_bytes = pd.DataFrame(rows).to_csv(index=False).encode()
    return archive.getvalue(), csv_bytes


class HistopathologyDataTests(unittest.TestCase):
    def test_patient_grouped_splits_are_disjoint(self):
        z, csv = fixture_archive()
        dataset = load_manifest_zip(z, csv, image_size=32)
        splits = patient_grouped_split(dataset, seed=13)
        groups = [set(dataset.manifest.iloc[idx].patient_id) for idx in splits.values()]
        self.assertFalse(groups[0] & groups[1])
        self.assertFalse(groups[0] & groups[2])
        self.assertFalse(groups[1] & groups[2])
        self.assertEqual(dataset.images.dtype, np.uint8)
        self.assertEqual(dataset.images.shape[1:], (32, 32, 3))

    def test_rejects_path_traversal(self):
        z, csv = fixture_archive(path_escape=True)
        with self.assertRaisesRegex(ValueError, "unsafe"):
            load_manifest_zip(z, csv, image_size=32)

    def test_rejects_manifest_missing_patient_identifier(self):
        z, csv = fixture_archive()
        frame = pd.read_csv(io.BytesIO(csv)).drop(columns="patient_id")
        with self.assertRaisesRegex(ValueError, "patient_id"):
            load_manifest_zip(z, frame.to_csv(index=False).encode(), image_size=32)


class HistopathologyEvaluationTests(unittest.TestCase):
    def test_temperature_is_fit_and_applied_to_patient_probabilities(self):
        y = np.array([0, 0, 1, 1, 0, 1])
        p = np.array([[.6, .4], [.7, .3], [.4, .6], [.3, .7], [.8, .2], [.2, .8]])
        temp = fit_temperature(p, y)
        calibrated = apply_temperature(p, temp)
        self.assertTrue(np.isfinite(temp))
        np.testing.assert_allclose(calibrated.sum(axis=1), 1.0)
        self.assertTrue(np.isfinite(calibrated).all())

    def test_metrics_are_patient_level_and_include_specificity_and_ci(self):
        patients = pd.DataFrame({"patient_id": [f"p{i}" for i in range(8)],
                                 "label_index": [0, 0, 0, 0, 1, 1, 1, 1]})
        probs = np.array([[.9, .1], [.8, .2], [.7, .3], [.6, .4],
                          [.2, .8], [.1, .9], [.3, .7], [.4, .6]])
        metrics, _, _, out = evaluate_patient_predictions(patients, probs, ["benign", "malignant"], 1.2)
        self.assertEqual(len(out), len(patients))
        self.assertIn("macro_specificity", metrics)
        self.assertIsNotNone(metrics["accuracy"]["ci95"][0])
        self.assertEqual(out.predicted_label.nunique(), 2)


if __name__ == "__main__":
    unittest.main()
