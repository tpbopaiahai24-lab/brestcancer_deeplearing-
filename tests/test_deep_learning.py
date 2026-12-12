"""Tests for leakage-safe data preparation, training, persistence, and prediction."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from deep_learning.data_preprocessing import prepare_data, select_model_frame
from deep_learning.evaluation import evaluate_predictions
from deep_learning.prediction import load_preprocessor, predict_frame, save_preprocessor
from deep_learning.training import train_experiment
from wdbc.data import load_wdbc


def _config(epochs=2):
    return {"hidden_layers": 1, "neurons": 12, "activation": "relu", "dropout": .1,
            "batch_normalization": True, "optimizer": "Adam", "learning_rate": .001,
            "batch_size": 32, "epochs": epochs, "early_stopping": True,
            "patience": 1, "seed": 42}


class TestDeepLearningPreprocessing(unittest.TestCase):
    def test_target_is_never_selected_as_an_input(self):
        frame = pd.DataFrame({"amount": [1., 2., 3., 4., 5., 6.],
                              "group": ["a", "b", "a", "b", "a", "b"],
                              "outcome": ["x", "y", "x", "y", "x", "y"]})
        with self.assertRaisesRegex(ValueError, "target column"):
            select_model_frame(frame, "outcome", ["amount", "outcome"])
        X, y, columns = select_model_frame(frame, "outcome", ["amount", "group"])
        self.assertEqual(columns, ["amount", "group"])
        self.assertNotIn("outcome", X.columns)
        self.assertEqual(len(y), len(X))

    def test_preprocessor_is_fit_on_training_rows_only(self):
        n = 120
        frame = pd.DataFrame({"measurement": np.r_[100000., np.arange(1, n, dtype=float)],
                              "category": ["A", "B"] * (n // 2),
                              "target": ["case", "control"] * (n // 2)})
        X, y, _ = select_model_frame(frame, "target")
        prepared = prepare_data(X, y, test_size=.2, random_state=42)
        numeric_pipeline = {name: transformer for name, transformer, _ in prepared.preprocessor.transformers_}["numeric"]
        fitted_mean = numeric_pipeline.named_steps["scaler"].mean_[0]
        self.assertNotAlmostEqual(fitted_mean, X["measurement"].mean(), places=3)
        self.assertTrue(np.isfinite(prepared.X_test).all())
        self.assertEqual(prepared.task, "binary")

    def test_multiclass_stratified_preparation(self):
        n = 90
        X = pd.DataFrame({"x": np.arange(n, dtype=float), "kind": ["a", "b", "c"] * 30})
        y = pd.Series(["alpha", "beta", "gamma"] * 30)
        prepared = prepare_data(X, y, test_size=.2, random_state=7)
        self.assertEqual(prepared.task, "multiclass")
        self.assertEqual(len(prepared.class_names), 3)
        self.assertEqual(set(prepared.y_test), {0, 1, 2})

    def test_unknown_categories_are_supported_at_prediction(self):
        X = pd.DataFrame({"value": [1., 2., 3., 4., 5., 6., 7., 8.],
                          "group": ["a", "b"] * 4})
        y = pd.Series(["n", "y"] * 4)
        prepared = prepare_data(X, y, test_size=.25, random_state=2)
        with tempfile.TemporaryDirectory() as temp:
            path = str(Path(temp) / "preprocessor.joblib")
            save_preprocessor(prepared.preprocessor, path)
            prepared.preprocessor = load_preprocessor(path)

        class FixedModel:
            def predict(self, inputs, verbose=0):
                return np.full((len(inputs), 1), .75, dtype=float)

        output = predict_frame(FixedModel(), prepared.preprocessor,
                               pd.DataFrame({"group": ["unseen"], "value": [2.5], "extra": [1]}),
                               ["value", "group"], prepared.class_names, "DNN")
        self.assertEqual(output.loc[0, "prediction"], prepared.class_names[1])
        self.assertAlmostEqual(float(output.loc[0, "confidence"]), .75)


class TestDeepLearningTraining(unittest.TestCase):
    def test_wdbc_binary_training_save_load_and_prediction(self):
        try:
            import tensorflow as tf
        except ImportError:
            self.skipTest("TensorFlow is not installed")
        ds = load_wdbc()
        X = pd.DataFrame(ds.X, columns=ds.feature_names)
        labels = pd.Series(np.where(ds.y == 1, "malignant", "benign"))
        X, labels, _ = select_model_frame(pd.concat([X, labels.rename("diagnosis")], axis=1), "diagnosis")
        prepared = prepare_data(X, labels, test_size=.2)
        with tempfile.TemporaryDirectory() as temp:
            path = str(Path(temp) / "wdbc.keras")
            result = train_experiment(prepared, "DNN", _config(), path)
            metrics = evaluate_predictions(result["test_labels"], result["probabilities"],
                                           result["class_names"], result["training_seconds"])
            loaded = tf.keras.models.load_model(path)
            output = predict_frame(loaded, result["preprocessor"], X.iloc[:3],
                                   result["feature_columns"], result["class_names"], "DNN")
            self.assertTrue(Path(path).is_file())
            self.assertEqual(len(output), 3)
            self.assertIn("roc_auc", metrics)
            self.assertGreaterEqual(metrics["accuracy"], 0)

    def test_multiclass_dnn_and_experimental_cnn_train(self):
        try:
            import tensorflow  # noqa: F401
        except ImportError:
            self.skipTest("TensorFlow is not installed")
        rng = np.random.default_rng(7)
        n = 120
        X = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n),
                          "type": np.resize(["a", "b", "c"], n)})
        labels = pd.Series(np.resize(["low", "middle", "high"], n))
        prepared = prepare_data(X, labels, test_size=.2, random_state=17)
        config = _config(epochs=1)
        with tempfile.TemporaryDirectory() as temp:
            for architecture in ("DNN", "1D-CNN"):
                path = str(Path(temp) / f"{architecture}.keras")
                result = train_experiment(prepared, architecture, config, path)
                metrics = evaluate_predictions(result["test_labels"], result["probabilities"],
                                               result["class_names"], result["training_seconds"])
                self.assertTrue(Path(path).is_file())
                self.assertEqual(len(metrics["confusion_matrix"]), 3)
                self.assertIsNotNone(metrics["roc_auc"])


if __name__ == "__main__":
    unittest.main()
