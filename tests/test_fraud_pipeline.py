"""Unit and integration tests for credit card fraud detection."""

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DATA_PATH, EXPECTED_COLUMNS, FEATURE_COLUMNS, METRICS_PATH, MODEL_PATH
from src.data_preprocessing import (
    amount_summary,
    build_splits,
    dataset_overview,
    make_preprocessor,
)
from src.evaluate import has_probability, positive_scores, score_predictions, selection_key
from src.predict import load_bundle, predict_batch, predict_transaction


def _make_synthetic_frame(n_legit: int = 100, n_fraud: int = 20, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n_total = n_legit + n_fraud
    data = {col: rng.normal(0.0, 1.0, size=n_total) for col in FEATURE_COLUMNS}
    data["Time"] = np.linspace(0, 1000, n_total)
    data["Amount"] = rng.uniform(1.0, 250.0, size=n_total)
    # Separate fraud rows slightly on V14/V10 so classifiers can learn cleanly.
    labels = np.array([0] * n_legit + [1] * n_fraud, dtype=int)
    data["V14"][labels == 1] -= 4.0
    data["V10"][labels == 1] -= 3.0
    data["Class"] = labels
    return pd.DataFrame(data, columns=EXPECTED_COLUMNS)


class TestDataPreprocessing(unittest.TestCase):
    def test_dataset_overview_and_amount_summary(self):
        frame = _make_synthetic_frame(n_legit=50, n_fraud=10)
        # Inject one duplicate row and verify overview counts it.
        with_dup = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
        overview = dataset_overview(with_dup)
        self.assertEqual(overview["rows"], 61)
        self.assertEqual(overview["columns"], 31)
        self.assertEqual(overview["missing_total"], 0)
        self.assertEqual(overview["duplicate_rows"], 1)
        self.assertEqual(overview["legitimate"], 51)
        self.assertEqual(overview["fraud"], 10)
        self.assertFalse(overview["matches_published_ulb_kaggle"])

        summary = amount_summary(frame)
        self.assertEqual(list(summary.index), ["Legitimate", "Fraudulent"])
        self.assertEqual(int(summary.loc["Fraudulent", "count"]), 10)

    def test_build_splits_deduplicates_before_splitting(self):
        frame = _make_synthetic_frame(n_legit=80, n_fraud=20)
        dup_row = frame.iloc[[0]]
        with_dups = pd.concat([frame, dup_row, dup_row], ignore_index=True)

        splits = build_splits(with_dups)
        self.assertEqual(splits.raw_rows, 102)
        self.assertEqual(splits.duplicates_removed, 2)
        self.assertEqual(len(splits.X_train) + len(splits.X_test), 100)
        self.assertEqual(len(splits.X_fit) + len(splits.X_val), len(splits.X_train))

        # Verify zero overlap between train and test rows.
        train_tuples = set(map(tuple, splits.X_train.to_numpy()))
        test_tuples = set(map(tuple, splits.X_test.to_numpy()))
        self.assertTrue(train_tuples.isdisjoint(test_tuples))

    def test_build_splits_requires_both_classes(self):
        frame = _make_synthetic_frame(n_legit=50, n_fraud=0)
        with self.assertRaises(ValueError):
            build_splits(frame)

    def test_preprocessor_handles_missing_values_from_training_median(self):
        frame = _make_synthetic_frame(n_legit=40, n_fraud=10)
        splits = build_splits(frame)
        prep = make_preprocessor()
        prep.fit(splits.X_fit)
        row_with_nan = splits.X_test.iloc[[0]].copy()
        row_with_nan.iloc[0, 0] = np.nan
        transformed = prep.transform(row_with_nan)
        self.assertFalse(np.isnan(transformed).any())


class TestEvaluateAndPredict(unittest.TestCase):
    def test_score_predictions_and_selection_key(self):
        y_true = np.array([0, 0, 0, 0, 1, 1])
        y_pred = np.array([0, 0, 0, 1, 1, 0])
        scores = np.array([0.05, 0.1, 0.2, 0.7, 0.9, 0.4])
        metrics = score_predictions("DemoModel", y_true, y_pred, scores)

        self.assertEqual(metrics["true_negative"], 3)
        self.assertEqual(metrics["false_positive"], 1)
        self.assertEqual(metrics["false_negative"], 1)
        self.assertEqual(metrics["true_positive"], 1)
        self.assertAlmostEqual(metrics["precision"], 0.5)
        self.assertAlmostEqual(metrics["recall"], 0.5)
        self.assertAlmostEqual(metrics["f1"], 0.5)
        self.assertIsNotNone(metrics["roc_auc"])
        self.assertIsNotNone(metrics["pr_auc"])

        high_acc_zero_f1 = {"f1": 0.0, "pr_auc": 0.2, "recall": 0.0, "precision": 0.0}
        better_f1 = {"f1": 0.7, "pr_auc": 0.6, "recall": 0.8, "precision": 0.62}
        self.assertGreater(selection_key(better_f1), selection_key(high_acc_zero_f1))

    def test_predict_transaction_with_probabilistic_and_svm_pipelines(self):
        frame = _make_synthetic_frame(n_legit=60, n_fraud=20)
        X = frame[FEATURE_COLUMNS]
        y = frame["Class"]

        lr_pipe = Pipeline([("prep", make_preprocessor()), ("model", LogisticRegression())])
        lr_pipe.fit(X, y)
        self.assertTrue(has_probability(lr_pipe))
        self.assertIsNotNone(positive_scores(lr_pipe, X.iloc[:5]))

        bundle = {
            "pipeline": lr_pipe,
            "feature_columns": list(FEATURE_COLUMNS),
            "model_name": "Logistic Regression",
        }
        row_with_class = frame.iloc[-1].to_dict()
        result = predict_transaction(row_with_class, bundle)
        self.assertIn(result["prediction"], (0, 1))
        self.assertIsNotNone(result["fraud_probability"])
        self.assertEqual(result["model_name"], "Logistic Regression")

        svm_pipe = Pipeline([("prep", make_preprocessor()), ("model", LinearSVC(dual=False))])
        svm_pipe.fit(X, y)
        self.assertFalse(has_probability(svm_pipe))
        svm_bundle = {
            "pipeline": svm_pipe,
            "feature_columns": list(FEATURE_COLUMNS),
            "model_name": "Support Vector Machine",
        }
        svm_result = predict_transaction(row_with_class, svm_bundle)
        self.assertIsNone(svm_result["fraud_probability"])

    def test_predict_batch_scores_dataframe_without_leakage(self):
        frame = _make_synthetic_frame(n_legit=40, n_fraud=10)
        pipe = Pipeline([("prep", make_preprocessor()), ("model", LogisticRegression())])
        pipe.fit(frame[FEATURE_COLUMNS], frame["Class"])
        bundle = {
            "pipeline": pipe,
            "feature_columns": list(FEATURE_COLUMNS),
            "model_name": "LR",
        }
        scored = predict_batch(frame, bundle)
        self.assertEqual(len(scored), len(frame))
        self.assertIn("predicted_class", scored.columns)
        self.assertIn("predicted_label", scored.columns)
        self.assertIn("fraud_probability", scored.columns)
        self.assertTrue(((scored["fraud_probability"] >= 0.0) & (scored["fraud_probability"] <= 1.0)).all())

    def test_predict_transaction_validation_and_bundle_loading(self):
        frame = _make_synthetic_frame(n_legit=30, n_fraud=10)
        pipe = Pipeline([("prep", make_preprocessor()), ("model", LogisticRegression())])
        pipe.fit(frame[FEATURE_COLUMNS], frame["Class"])
        bundle = {
            "pipeline": pipe,
            "feature_columns": list(FEATURE_COLUMNS),
            "model_name": "LR",
        }

        missing_feat = frame.iloc[0].to_dict()
        missing_feat.pop("Amount")
        with self.assertRaises(ValueError):
            predict_transaction(missing_feat, bundle)

        nan_feat = frame.iloc[0].to_dict()
        nan_feat["V1"] = float("nan")
        with self.assertRaises(ValueError):
            predict_transaction(nan_feat, bundle)

        with tempfile.TemporaryDirectory() as tmpdir:
            missing_path = Path(tmpdir) / "missing.pkl"
            with self.assertRaises(FileNotFoundError):
                load_bundle(missing_path)

            bad_path = Path(tmpdir) / "bad.pkl"
            joblib.dump({"pipeline": pipe}, bad_path)
            with self.assertRaises(ValueError):
                load_bundle(bad_path)


class TestArtifactsAndApp(unittest.TestCase):
    def test_direct_predict_script_help(self):
        proc = subprocess.run(
            [sys.executable, str(PROJECT_ROOT / "src" / "predict.py"), "--help"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertIn("--demo", proc.stdout)

    @unittest.skipUnless(
        DATA_PATH.exists() and MODEL_PATH.exists() and METRICS_PATH.exists(),
        "Trained model, dataset, and metrics artifacts required for app smoke test",
    )
    def test_streamlit_app_pages_render_without_exceptions(self):
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(str(PROJECT_ROOT / "app" / "app.py"), default_timeout=30)
        at.run()
        self.assertEqual(len(at.exception), 0, msg=str(at.exception))

        # Inject a real fraud into the live stream and verify no exceptions.
        at.button[2].click().run()
        self.assertEqual(len(at.exception), 0, msg=str(at.exception))

        at.sidebar.radio[0].set_value("Model Performance").run()
        self.assertEqual(len(at.exception), 0, msg=str(at.exception))

        at.sidebar.radio[0].set_value("Instant Check & Batch CSV").run()
        self.assertEqual(len(at.exception), 0, msg=str(at.exception))

        # Click "Fraudulent Example" preset and confirm HIGH RISK verdict renders live.
        at.button[1].click().run()
        self.assertEqual(len(at.exception), 0, msg=str(at.exception))
        joined = "\n".join(m.value for m in at.markdown)
        self.assertIn("HIGH RISK", joined)


if __name__ == "__main__":
    unittest.main()
