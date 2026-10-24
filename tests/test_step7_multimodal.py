"""
tests/test_step7_multimodal.py

Unit and integration tests for Step 7: Multimodal Early Fusion (76-D) + Logistic Regression.

Verifies all 18 requirements:
1. Exact cohort size = 7,685.
2. Exact 20 spectral dimensions.
3. Exact 56 image dimensions.
4. Exact 76 fused dimensions.
5. Exact frozen folds reused.
6. No train/validation row overlap.
7. No train/validation plant-group overlap.
8. Plant-7 excluded from training.
9. Plant-7 retained in validation when applicable (Fold 4).
10. No NaN or Inf in features, predictions, or probabilities.
11. Exact row alignment between spectral and image features.
12. Correct Logistic Regression configuration (max_iter=300, random_state=42).
13. Prediction length equals validation length.
14. Probability matrix has 3 classes and valid distributions.
15. Deterministic predictions.
16. Artifact reload works from disk.
17. Overall Macro F1 calculation verified.
18. Early-Stage Macro F1 calculation verified.
"""

import os
import sys
import json
import pickle
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.preprocessing.preprocess import get_early_stage_mask

DATA_DIR = REPO_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
PLS_DA_DIR = PROCESSED_DIR / "pls_da"
IMAGE_FEATURES_DIR = PROCESSED_DIR / "image_features"
MULTIMODAL_DIR = PROCESSED_DIR / "multimodal"

COHORT_CSV = PROCESSED_DIR / "cohort_metadata.csv"
FOLD_CSV = PROCESSED_DIR / "fold_assignments.csv"
SUMMARY_CSV = MULTIMODAL_DIR / "multimodal_fold_summary.csv"
SUMMARY_JSON = MULTIMODAL_DIR / "multimodal_summary.json"
INCONC_INDICES = {5610, 5611, 5612}


class TestStep7Multimodal(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.has_prereqs = COHORT_CSV.exists() and FOLD_CSV.exists()
        cls.has_artifacts = SUMMARY_CSV.exists() and SUMMARY_JSON.exists()
        if cls.has_prereqs:
            cls.df_cohort = pd.read_csv(COHORT_CSV)
            cls.df_folds = pd.read_csv(FOLD_CSV)
            cls.early_mask = get_early_stage_mask(cls.df_cohort)

        if cls.has_artifacts:
            cls.df_summary = pd.read_csv(SUMMARY_CSV)
            with open(SUMMARY_JSON, "r", encoding="utf-8") as f:
                cls.summary_json = json.load(f)

    def setUp(self):
        if not (self.has_prereqs and self.has_artifacts):
            self.skipTest("Step 7 artifacts or prerequisites missing.")

    def test_01_exact_cohort_size_7685(self):
        """1. Verify exact cohort size = 7,685 across cohort, folds, and validation coverage."""
        self.assertEqual(len(self.df_cohort), 7685)
        self.assertEqual(len(self.df_folds), 7685)
        total_val_rows = sum(self.df_summary["val_rows"])
        self.assertEqual(total_val_rows, 7685)

    def test_02_exact_20_spectral_dimensions(self):
        """2. Verify input spectral representations have strictly 20 dimensions."""
        for fold_num in range(1, 6):
            tr_pls = np.load(PLS_DA_DIR / f"fold_{fold_num}" / "train_pls.npy")
            va_pls = np.load(PLS_DA_DIR / f"fold_{fold_num}" / "val_pls.npy")
            self.assertEqual(tr_pls.shape[1], 20)
            self.assertEqual(va_pls.shape[1], 20)

    def test_03_exact_56_image_dimensions(self):
        """3. Verify input image representations have strictly 56 dimensions."""
        for fold_num in range(1, 6):
            tr_img = np.load(IMAGE_FEATURES_DIR / f"fold_{fold_num}" / "train_image_features.npy")
            va_img = np.load(IMAGE_FEATURES_DIR / f"fold_{fold_num}" / "val_image_features.npy")
            self.assertEqual(tr_img.shape[1], 56)
            self.assertEqual(va_img.shape[1], 56)

    def test_04_exact_76_fused_dimensions(self):
        """4. Verify fused representations have strictly 20 + 56 = 76 dimensions."""
        for fold_num in range(1, 6):
            fused_tr = np.load(MULTIMODAL_DIR / f"fold_{fold_num}" / "fused_train.npy")
            fused_va = np.load(MULTIMODAL_DIR / f"fold_{fold_num}" / "fused_val.npy")
            self.assertEqual(fused_tr.shape[1], 76)
            self.assertEqual(fused_va.shape[1], 76)

    def test_05_exact_frozen_folds_reused(self):
        """5. Verify exact frozen Step-4 fold assignments were reused without alteration."""
        expected_train_fit = [6141, 6218, 6131, 6125, 6113]
        expected_val = [1541, 1464, 1551, 1560, 1569]
        self.assertEqual(self.df_summary["train_fit_rows"].tolist(), expected_train_fit)
        self.assertEqual(self.df_summary["val_rows"].tolist(), expected_val)

    def test_06_no_train_val_row_overlap(self):
        """6. Verify zero leakage: train and validation rows are strictly disjoint in each fold."""
        for fold_num in range(1, 6):
            tr_idx = np.load(MULTIMODAL_DIR / f"fold_{fold_num}" / "train_indices.npy")
            va_idx = np.load(MULTIMODAL_DIR / f"fold_{fold_num}" / "val_indices.npy")
            overlap = set(tr_idx).intersection(set(va_idx))
            self.assertEqual(len(overlap), 0, f"Fold {fold_num} has {len(overlap)} overlapping rows!")

    def test_07_no_train_val_plant_group_overlap(self):
        """7. Verify zero leakage: train and validation plant groups are strictly disjoint."""
        for fold_num in range(1, 6):
            tr_idx = np.load(MULTIMODAL_DIR / f"fold_{fold_num}" / "train_indices.npy")
            va_idx = np.load(MULTIMODAL_DIR / f"fold_{fold_num}" / "val_indices.npy")
            tr_groups = set(self.df_folds.loc[tr_idx, "plant_group"].unique())
            va_groups = set(self.df_folds.loc[va_idx, "plant_group"].unique())
            overlap = tr_groups.intersection(va_groups)
            self.assertEqual(len(overlap), 0, f"Fold {fold_num} has overlapping plant groups: {overlap}")

    def test_08_plant7_excluded_from_training(self):
        """8. ABSOLUTE INVARIANT: The 3 inconclusive Plant-7 rows must never be in training."""
        for fold_num in range(1, 6):
            tr_idx = set(np.load(MULTIMODAL_DIR / f"fold_{fold_num}" / "train_indices.npy").tolist())
            leak = INCONC_INDICES.intersection(tr_idx)
            self.assertEqual(len(leak), 0, f"Fold {fold_num} included inconclusive rows in training: {leak}")

    def test_09_plant7_retained_in_validation_when_applicable(self):
        """9. Verify Plant-7 inconclusive rows are retained in validation exclusively in Fold 4."""
        for fold_num in range(1, 6):
            va_idx = set(np.load(MULTIMODAL_DIR / f"fold_{fold_num}" / "val_indices.npy").tolist())
            inconc_present = len(INCONC_INDICES.intersection(va_idx))
            if fold_num == 4:
                self.assertEqual(inconc_present, 3, "Fold 4 validation missing inconclusive Plant-7 rows!")
            else:
                self.assertEqual(inconc_present, 0, f"Fold {fold_num} unexpectedly contains inconclusive rows in val!")

    def test_10_no_nan_or_inf(self):
        """10. Verify zero NaN and zero Inf across all multimodal arrays, predictions, and probabilities."""
        for fold_num in range(1, 6):
            fold_dir = MULTIMODAL_DIR / f"fold_{fold_num}"
            fused_tr = np.load(fold_dir / "fused_train.npy")
            fused_va = np.load(fold_dir / "fused_val.npy")
            preds = np.load(fold_dir / "predictions.npy")
            probs = np.load(fold_dir / "probabilities.npy")

            self.assertFalse(np.isnan(fused_tr).any())
            self.assertFalse(np.isinf(fused_tr).any())
            self.assertFalse(np.isnan(fused_va).any())
            self.assertFalse(np.isinf(fused_va).any())
            self.assertFalse(np.isnan(preds).any())
            self.assertFalse(np.isnan(probs).any())
            self.assertFalse(np.isinf(probs).any())

    def test_11_exact_row_alignment_between_spectral_and_image(self):
        """11. Verify exact alignment between spectral and image features in fused matrix."""
        for fold_num in range(1, 6):
            tr_pls = np.load(PLS_DA_DIR / f"fold_{fold_num}" / "train_pls.npy")
            tr_img = np.load(IMAGE_FEATURES_DIR / f"fold_{fold_num}" / "train_image_features.npy")
            fused_tr = np.load(MULTIMODAL_DIR / f"fold_{fold_num}" / "fused_train.npy")

            self.assertTrue(np.allclose(fused_tr[:, :20], tr_pls, atol=1e-6))
            self.assertTrue(np.allclose(fused_tr[:, 20:], tr_img, atol=1e-6))

            va_pls = np.load(PLS_DA_DIR / f"fold_{fold_num}" / "val_pls.npy")
            va_img = np.load(IMAGE_FEATURES_DIR / f"fold_{fold_num}" / "val_image_features.npy")
            fused_va = np.load(MULTIMODAL_DIR / f"fold_{fold_num}" / "fused_val.npy")

            self.assertTrue(np.allclose(fused_va[:, :20], va_pls, atol=1e-6))
            self.assertTrue(np.allclose(fused_va[:, 20:], va_img, atol=1e-6))

    def test_12_correct_logistic_regression_configuration(self):
        """12. Verify LogisticRegression configuration: max_iter=300, random_state=42."""
        for fold_num in range(1, 6):
            with open(MULTIMODAL_DIR / f"fold_{fold_num}" / "model.pkl", "rb") as f:
                model = pickle.load(f)
            self.assertEqual(model.max_iter, 300)
            self.assertEqual(model.random_state, 42)
            self.assertTrue(np.array_equal(model.classes_, np.array([1, 2, 3])))

    def test_13_prediction_length_equals_validation_length(self):
        """13. Verify prediction array length equals validation set size."""
        for fold_num in range(1, 6):
            va_idx = np.load(MULTIMODAL_DIR / f"fold_{fold_num}" / "val_indices.npy")
            preds = np.load(MULTIMODAL_DIR / f"fold_{fold_num}" / "predictions.npy")
            self.assertEqual(len(preds), len(va_idx))

    def test_14_probability_matrix_has_3_classes(self):
        """14. Verify probability matrix has shape (N_val, 3) and rows sum to 1."""
        for fold_num in range(1, 6):
            va_idx = np.load(MULTIMODAL_DIR / f"fold_{fold_num}" / "val_indices.npy")
            probs = np.load(MULTIMODAL_DIR / f"fold_{fold_num}" / "probabilities.npy")
            self.assertEqual(probs.shape, (len(va_idx), 3))
            self.assertTrue((probs >= 0.0).all())
            self.assertTrue((probs <= 1.0).all())
            self.assertTrue(np.allclose(probs.sum(axis=1), 1.0, atol=1e-5))

    def test_15_deterministic_predictions(self):
        """15. Verify prediction determinism: re-prediction matches saved predictions exactly."""
        for fold_num in range(1, 6):
            with open(MULTIMODAL_DIR / f"fold_{fold_num}" / "model.pkl", "rb") as f:
                model = pickle.load(f)
            fused_va = np.load(MULTIMODAL_DIR / f"fold_{fold_num}" / "fused_val.npy")
            preds_saved = np.load(MULTIMODAL_DIR / f"fold_{fold_num}" / "predictions.npy")
            probs_saved = np.load(MULTIMODAL_DIR / f"fold_{fold_num}" / "probabilities.npy")

            preds_fresh = model.predict(fused_va)
            probs_fresh = model.predict_proba(fused_va)

            self.assertTrue(np.array_equal(preds_fresh, preds_saved))
            self.assertTrue(np.allclose(probs_fresh, probs_saved, atol=1e-6))

    def test_16_artifact_reload_works(self):
        """16. Verify all expected saved artifact files exist and reload cleanly."""
        self.assertTrue(SUMMARY_CSV.exists())
        self.assertTrue(SUMMARY_JSON.exists())
        for fold_num in range(1, 6):
            fold_dir = MULTIMODAL_DIR / f"fold_{fold_num}"
            for fname in [
                "train_indices.npy", "val_indices.npy", "fused_train.npy",
                "fused_val.npy", "predictions.npy", "probabilities.npy",
                "metrics.json", "model.pkl"
            ]:
                self.assertTrue((fold_dir / fname).exists(), f"Missing {fold_dir / fname}")

    def test_17_overall_macro_f1_calculation(self):
        """17. Verify saved overall Macro F1 metric matches ground truth calculation."""
        for fold_num in range(1, 6):
            va_idx = np.load(MULTIMODAL_DIR / f"fold_{fold_num}" / "val_indices.npy")
            preds = np.load(MULTIMODAL_DIR / f"fold_{fold_num}" / "predictions.npy")
            y_val = self.df_folds.loc[va_idx, "class"].values
            expected_f1 = f1_score(y_val, preds, average="macro")

            with open(MULTIMODAL_DIR / f"fold_{fold_num}" / "metrics.json", "r", encoding="utf-8") as f:
                saved_metrics = json.load(f)
            self.assertAlmostEqual(saved_metrics["macro_f1"], expected_f1, places=5)

    def test_18_early_stage_macro_f1_calculation(self):
        """18. Verify saved Early-Stage Macro F1 metric matches ground truth calculation."""
        for fold_num in range(1, 6):
            va_idx = np.load(MULTIMODAL_DIR / f"fold_{fold_num}" / "val_indices.npy")
            preds = np.load(MULTIMODAL_DIR / f"fold_{fold_num}" / "predictions.npy")
            y_val = self.df_folds.loc[va_idx, "class"].values
            va_early = self.early_mask[va_idx]
            expected_early_f1 = f1_score(y_val[va_early], preds[va_early], average="macro")

            with open(MULTIMODAL_DIR / f"fold_{fold_num}" / "metrics.json", "r", encoding="utf-8") as f:
                saved_metrics = json.load(f)
            self.assertAlmostEqual(saved_metrics["early_stage_macro_f1"], expected_early_f1, places=5)


if __name__ == "__main__":
    unittest.main()
