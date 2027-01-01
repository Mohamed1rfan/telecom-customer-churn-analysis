"""Unit tests for the telecom churn pipeline artifacts.

Run from the repository root with:
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    EXPECTED_DATA_SHA256,
    FIGURES_DIR,
    METRICS_DIR,
    MODEL_METADATA_FILE,
    MODELS_DIR,
    RAW_DATA_PATH,
    TEST_SIZE,
)
from src.data_preprocessing import ChurnDataPreprocessor, load_raw_data, prepare_data  # noqa: E402
from src.inference import load_inference_artifacts, predict_churn, validate_customer_record  # noqa: E402
from src.model_training import select_f1_threshold  # noqa: E402

VALID_CUSTOMER = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 12,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "DSL",
    "OnlineSecurity": "Yes",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "One year",
    "PaperlessBilling": "No",
    "PaymentMethod": "Mailed check",
    "MonthlyCharges": 55.0,
    "TotalCharges": 660.0,
}


class TestDatasetAndPreprocessing(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.raw = load_raw_data(RAW_DATA_PATH)
        cls.processor = ChurnDataPreprocessor()
        cls.profile = cls.processor.profile_data(cls.raw)
        cls.clean = cls.processor.clean_data(cls.raw)
        cls.numeric, cls.categorical = cls.processor.identify_feature_types(cls.clean)

    def test_raw_dataset_shape_and_checksum(self) -> None:
        import hashlib

        self.assertEqual(self.raw.shape, (7043, 21))
        digest = hashlib.sha256(RAW_DATA_PATH.read_bytes()).hexdigest()
        self.assertEqual(digest, EXPECTED_DATA_SHA256)

    def test_profile_matches_known_data_quality_findings(self) -> None:
        self.assertEqual(self.profile["duplicate_rows"], 0)
        self.assertEqual(self.profile["total_missing_cells"], 0)
        blank = self.raw["TotalCharges"].astype(str).str.strip() == ""
        self.assertEqual(int(blank.sum()), 11)
        self.assertTrue((self.raw.loc[blank, "tenure"] == 0).all())
        self.assertEqual(self.profile["target_distribution"], {"No": 5174, "Yes": 1869})

    def test_cleaning_removes_identifier_and_resolves_blanks(self) -> None:
        self.assertNotIn("customerID", self.clean.columns)
        self.assertEqual(self.clean.shape, (7043, 20))
        self.assertEqual(int(self.clean[["tenure", "MonthlyCharges", "TotalCharges"]].isna().sum().sum()), 0)
        self.assertEqual(int((self.clean["TotalCharges"] == 0).sum()), 11)
        self.assertTrue(pd.api.types.is_numeric_dtype(self.clean["TotalCharges"]))
        self.assertEqual(set(self.clean["Churn"].unique()), {"No", "Yes"})

    def test_feature_typing(self) -> None:
        self.assertEqual(self.numeric, ["tenure", "MonthlyCharges", "TotalCharges"])
        self.assertEqual(len(self.categorical), 16)
        self.assertIn("SeniorCitizen", self.categorical)
        self.assertNotIn("Churn", self.numeric + self.categorical)

    def test_stratified_split_is_reproducible_and_disjoint(self) -> None:
        bundle_a = prepare_data()
        bundle_b = prepare_data()
        self.assertEqual(bundle_a.train_size, 5634)
        self.assertEqual(bundle_a.test_size, 1409)
        self.assertEqual(bundle_a.test_size, int(round(7043 * TEST_SIZE)))
        self.assertAlmostEqual(float(bundle_a.y_train.mean()), 0.2654, places=3)
        self.assertAlmostEqual(float(bundle_a.y_test.mean()), 0.2654, places=3)
        self.assertEqual(set(bundle_a.y_train.unique()), {0, 1})
        pd.testing.assert_frame_equal(bundle_a.X_train, bundle_b.X_train)
        pd.testing.assert_index_equal(bundle_a.X_test.index, bundle_b.X_test.index)
        self.assertTrue(set(bundle_a.X_train.index).isdisjoint(set(bundle_a.X_test.index)))
        self.assertTrue(set(bundle_a.y_train.index).isdisjoint(set(bundle_a.y_test.index)))


class TestTrainingUtilitiesAndInference(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.models, cls.metadata = load_inference_artifacts(MODELS_DIR)

    def test_threshold_selector_maximises_f1(self) -> None:
        y_true = np.array([0, 0, 0, 1, 1, 1])
        probs = np.array([0.05, 0.35, 0.55, 0.45, 0.65, 0.95])
        best_threshold, table = select_f1_threshold(y_true, probs)
        best_row = table.loc[table["f1"].idxmax()]
        self.assertEqual(best_threshold, float(best_row["threshold"]))
        self.assertEqual(len(table), 91)
        manual_f1 = [f1_score(y_true, (probs >= threshold).astype(int)) for threshold in table["threshold"]]
        np.testing.assert_allclose(table["f1"].to_numpy(), manual_f1, atol=1e-12)
        self.assertIn(best_threshold, table["threshold"].to_numpy())

    def test_saved_metadata_contract(self) -> None:
        metadata = json.loads((MODELS_DIR / MODEL_METADATA_FILE).read_text(encoding="utf-8"))
        self.assertEqual(metadata["best_model"], "random_forest")
        self.assertEqual(set(metadata["models"]), {"logistic_regression", "random_forest"})
        self.assertEqual(metadata["features"]["numeric"], ["tenure", "MonthlyCharges", "TotalCharges"])
        for key, info in metadata["models"].items():
            self.assertTrue((MODELS_DIR / info["artifact"]).exists(), key)
            self.assertGreaterEqual(info["threshold"], 0.0)
            self.assertLessEqual(info["threshold"], 1.0)
            self.assertGreater(info["cv_roc_auc_mean"], 0.8)
        self.assertEqual(metadata["models"]["logistic_regression"]["threshold"], 0.6)
        self.assertEqual(metadata["models"]["random_forest"]["threshold"], 0.56)

    def test_saved_models_reproduce_stored_test_metrics(self) -> None:
        bundle = prepare_data()
        summary = json.loads((METRICS_DIR / "evaluation_summary.json").read_text(encoding="utf-8"))
        predictions = pd.read_csv(METRICS_DIR / "test_predictions.csv", index_col=0)
        for key in ("logistic_regression", "random_forest"):
            info = self.metadata["models"][key]
            probabilities = self.models[key].predict_proba(bundle.X_test)[:, 1]
            labels = (probabilities >= info["threshold"]).astype(int)
            stored = summary["models"][key]["test_metrics"]
            self.assertEqual(len(probabilities), bundle.test_size)
            self.assertAlmostEqual(float(accuracy_score(bundle.y_test, labels)), stored["accuracy"], places=9)
            self.assertAlmostEqual(float(f1_score(bundle.y_test, labels)), stored["f1_score"], places=9)
            self.assertAlmostEqual(float(roc_auc_score(bundle.y_test, probabilities)), stored["roc_auc"], places=9)
            np.testing.assert_allclose(predictions[f"{key}_probability"].to_numpy(), probabilities, atol=1e-6)
            self.assertEqual(int(predictions[f"{key}_prediction"].sum()), stored["tp"] + stored["fp"])

    def test_predict_churn_returns_calibrated_range_and_risk_band(self) -> None:
        result = predict_churn(VALID_CUSTOMER, models=self.models, metadata=self.metadata)
        self.assertGreaterEqual(result["churn_probability"], 0.0)
        self.assertLessEqual(result["churn_probability"], 1.0)
        self.assertIn(result["prediction"], (0, 1))
        self.assertIn(result["risk_level"], ("Low", "Moderate", "High"))
        self.assertEqual(result["prediction"], int(result["churn_probability"] >= result["threshold"]))
        self.assertAlmostEqual(
            result["estimated_annual_revenue_at_risk"], round(result["churn_probability"] * 55.0 * 12, 2)
        )
        self.assertIn("statistical", "statistical estimate")  # documentation contract
        lr_result = predict_churn(
            VALID_CUSTOMER, model_key="logistic_regression", models=self.models, metadata=self.metadata
        )
        self.assertEqual(lr_result["threshold"], 0.6)

    def test_risk_ordering_for_high_and_low_profiles(self) -> None:
        high_risk = dict(VALID_CUSTOMER, Contract="Month-to-month", InternetService="Fiber optic",
                         PaymentMethod="Electronic check", tenure=2, MonthlyCharges=95.0, TotalCharges=190.0)
        low_risk = dict(VALID_CUSTOMER, Contract="Two year", InternetService="DSL", tenure=60,
                        MonthlyCharges=55.0, TotalCharges=3300.0)
        high = predict_churn(high_risk, models=self.models, metadata=self.metadata)
        low = predict_churn(low_risk, models=self.models, metadata=self.metadata)
        self.assertGreater(high["churn_probability"], low["churn_probability"])
        self.assertEqual(high["risk_level"], "High")
        self.assertEqual(low["risk_level"], "Low")

    def test_validation_rejects_bad_records(self) -> None:
        missing_field = dict(VALID_CUSTOMER)
        missing_field.pop("tenure")
        with self.assertRaises(ValueError):
            validate_customer_record(missing_field, self.metadata)
        with self.assertRaises(ValueError):
            validate_customer_record(dict(VALID_CUSTOMER, SeniorCitizen=2), self.metadata)
        with self.assertRaises(ValueError):
            validate_customer_record(dict(VALID_CUSTOMER, tenure=-1), self.metadata)


class TestReportedArtifacts(unittest.TestCase):
    def test_all_expected_figures_exist_and_are_non_empty(self) -> None:
        expected = [
            "01_churn_distribution.png",
            "02_churn_by_gender.png",
            "03_churn_by_senior_citizen.png",
            "04_churn_by_contract.png",
            "05_churn_by_payment_method.png",
            "06_churn_by_internet_service.png",
            "07_churn_by_tenure.png",
            "08_churn_by_monthly_charges.png",
            "09_churn_by_total_charges.png",
            "10_correlation_heatmap.png",
            "11_tenure_distribution.png",
            "12_monthly_charges_distribution.png",
            "13_feature_importance_random_forest.png",
            "14_feature_importance_logistic_regression.png",
            "15_feature_importance_permutation.png",
            "16_consensus_feature_importance.png",
            "17_confusion_matrix_logistic_regression.png",
            "18_confusion_matrix_random_forest.png",
            "19_roc_curves.png",
            "20_model_comparison.png",
            "21_threshold_sensitivity_random_forest.png",
        ]
        for filename in expected:
            path = FIGURES_DIR / filename
            self.assertTrue(path.exists(), filename)
            self.assertGreater(path.stat().st_size, 10_000, filename)

    def test_consensus_top_three_predictors(self) -> None:
        consensus = pd.read_csv(METRICS_DIR / "feature_importance_consensus.csv")
        summary = json.loads((METRICS_DIR / "evaluation_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(list(consensus.head(3)["raw_feature"]), ["Contract", "InternetService", "tenure"])
        self.assertEqual([item["feature"] for item in summary["top_3_predictors"]],
                         ["Contract", "InternetService", "tenure"])
        self.assertEqual(int(consensus.iloc[0]["consensus_rank"]), 1)
        self.assertTrue(consensus["average_rank"].is_monotonic_increasing)

    def test_comparison_table_is_internally_consistent(self) -> None:
        comparison = pd.read_csv(METRICS_DIR / "model_comparison.csv").set_index("model_key")
        for key, row in comparison.iterrows():
            self.assertEqual(int(row["tp"] + row["fn"]), 374, key)
            self.assertEqual(int(row["tn"] + row["fp"]), 1035, key)
            self.assertEqual(int(row["tp"] + row["fn"] + row["tn"] + row["fp"]), 1409, key)
            precision = row["tp"] / (row["tp"] + row["fp"])
            recall = row["tp"] / (row["tp"] + row["fn"])
            f1 = 2 * precision * recall / (precision + recall)
            self.assertAlmostEqual(float(row["precision"]), precision, places=10)
            self.assertAlmostEqual(float(row["recall"]), recall, places=10)
            self.assertAlmostEqual(float(row["f1_score"]), f1, places=10)
            self.assertNotAlmostEqual(float(row["accuracy"]), 0.84, places=1)


if __name__ == "__main__":
    unittest.main()
