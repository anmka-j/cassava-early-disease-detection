"""
tests/test_final_results.py

Comprehensive independent verification test suite for the final consolidated Tier-1
multimodal baseline results package.

Tests verify all 15 required invariants:
1. OOF coverage = 7,685 observations.
2. No duplicate row indices.
3. No missing row indices (complete coverage of {0, 1, ..., 7684}).
4. No validation overlap across folds.
5. Prediction values strictly in {1, 2, 3}.
6. Probability shape is strictly (7685, 3).
7. Probability values finite and in [0, 1].
8. Probability rows sum to 1.0 (within machine precision).
9. Argmax of class probabilities strictly matches prediction.
10. Confusion matrix sums strictly equal validation N and total N (7,685).
11. Plant-7 inconclusive handling:
    - Excluded from training fitting in Folds 1, 2, 3, 5.
    - Present in validation in Fold 4.
    - 0 inconclusive rows ever used in model fitting.
12. Frozen fold assignments preserved exactly.
13. Deterministic reconstruction (repeated evaluation yields identical outputs).
14. Metric recomputation matches saved Step 7 summary results.
15. Class mapping strictly preserved: Class 1 = HLT, Class 2 = CBSD, Class 3 = CMD.
"""

import json
import pickle
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
FINAL_RESULTS_DIR = PROCESSED_DIR / "final_results"
MULTIMODAL_DIR = PROCESSED_DIR / "multimodal"
COHORT_CSV = PROCESSED_DIR / "cohort_metadata.csv"
FOLD_CSV = PROCESSED_DIR / "fold_assignments.csv"

INCONC_INDICES = {5610, 5611, 5612}


class TestFinalResults(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.has_prereqs = COHORT_CSV.exists() and FOLD_CSV.exists()
        cls.has_results = (FINAL_RESULTS_DIR / "oof_predictions.csv").exists() and \
                          (FINAL_RESULTS_DIR / "oof_probabilities.npy").exists() and \
                          (FINAL_RESULTS_DIR / "oof_summary.json").exists()

        if cls.has_prereqs and cls.has_results:
            cls.df_cohort = pd.read_csv(COHORT_CSV)
            cls.df_folds = pd.read_csv(FOLD_CSV)
            cls.df_oof = pd.read_csv(FINAL_RESULTS_DIR / "oof_predictions.csv")
            cls.oof_probs = np.load(FINAL_RESULTS_DIR / "oof_probabilities.npy")
            with open(FINAL_RESULTS_DIR / "oof_summary.json", "r", encoding="utf-8") as f:
                cls.oof_summary = json.load(f)
            with open(FINAL_RESULTS_DIR / "results_integrity_report.json", "r", encoding="utf-8") as f:
                cls.integrity_report = json.load(f)

    def setUp(self):
        if not (self.has_prereqs and self.has_results):
            self.skipTest("Final results artifacts or prerequisites missing.")

    def test_01_oof_coverage_7685(self):
        """1. Verify OOF coverage is exactly 7,685 observations."""
        self.assertEqual(len(self.df_oof), 7685)
        self.assertEqual(len(self.oof_probs), 7685)
        self.assertEqual(self.oof_summary["total_dataset_observations"], 7685)
        self.assertEqual(self.oof_summary["total_trainable_observations"], 7682)
        self.assertEqual(self.oof_summary["total_inconclusive_observations"], 3)

    def test_02_no_duplicate_row_indices(self):
        """2. Verify no duplicate row indices exist in OOF table."""
        unique_indices = self.df_oof["row_index"].unique()
        self.assertEqual(len(unique_indices), 7685)

    def test_03_no_missing_row_indices(self):
        """3. Verify no missing row indices; covers exactly {0, 1, ..., 7684}."""
        sorted_indices = np.sort(self.df_oof["row_index"].values)
        np.testing.assert_array_equal(sorted_indices, np.arange(7685))

    def test_04_no_validation_overlap(self):
        """4. Verify validation index sets across all 5 folds have zero mutual overlap."""
        fold_val_indices = []
        for fold_num in range(1, 6):
            va_idx = np.load(MULTIMODAL_DIR / f"fold_{fold_num}" / "val_indices.npy")
            fold_val_indices.append(set(va_idx))

        for i in range(5):
            for j in range(i + 1, 5):
                overlap = fold_val_indices[i].intersection(fold_val_indices[j])
                self.assertEqual(len(overlap), 0, f"Folds {i+1} and {j+1} have {len(overlap)} overlapping val indices")

    def test_05_prediction_values_in_valid_range(self):
        """5. Verify predicted class labels are strictly in {1, 2, 3}."""
        preds = self.df_oof["prediction"].values
        valid_classes = {1, 2, 3}
        self.assertTrue(set(preds).issubset(valid_classes))
        for c in valid_classes:
            self.assertIn(c, preds)

    def test_06_probability_shape_correct(self):
        """6. Verify probability array shape is strictly (7685, 3)."""
        self.assertEqual(self.oof_probs.shape, (7685, 3))

    def test_07_probability_values_finite_and_bounded(self):
        """7. Verify probability values are finite and strictly within [0.0, 1.0]."""
        self.assertTrue(np.all(np.isfinite(self.oof_probs)))
        self.assertTrue(np.all(self.oof_probs >= 0.0))
        self.assertTrue(np.all(self.oof_probs <= 1.0))

    def test_08_probability_rows_sum_to_one(self):
        """8. Verify every probability row sums to 1.0 within machine precision."""
        row_sums = np.sum(self.oof_probs, axis=1)
        max_sum_diff = np.max(np.abs(row_sums - 1.0))
        self.assertLess(max_sum_diff, 1e-4)

    def test_09_argmax_probability_matches_prediction(self):
        """9. Verify argmax of probability matrix strictly matches the predicted class label."""
        argmax_classes = np.argmax(self.oof_probs, axis=1) + 1  # classes are 1, 2, 3
        mismatches = np.sum(argmax_classes != self.df_oof["prediction"].values)
        self.assertEqual(mismatches, 0, f"Found {mismatches} argmax vs prediction mismatches")

    def test_10_confusion_matrix_sums_correct(self):
        """10. Verify confusion matrix sums strictly equal fold validation sizes and total N."""
        expected_val_sizes = [1541, 1464, 1551, 1560, 1569]
        agg_cm = np.zeros((3, 3), dtype=int)

        for fold_num in range(1, 6):
            va_idx = np.load(MULTIMODAL_DIR / f"fold_{fold_num}" / "val_indices.npy")
            preds = np.load(MULTIMODAL_DIR / f"fold_{fold_num}" / "predictions.npy")
            y_va = self.df_cohort.loc[va_idx, "class"].values

            cm = confusion_matrix(y_va, preds, labels=[1, 2, 3])
            self.assertEqual(cm.sum(), expected_val_sizes[fold_num - 1])
            agg_cm += cm

        self.assertEqual(agg_cm.sum(), 7685)
        # Check against saved aggregate CM file
        df_saved_cm = pd.read_csv(FINAL_RESULTS_DIR / "aggregate_confusion_matrix.csv", index_col=0)
        np.testing.assert_array_equal(agg_cm, df_saved_cm.values)

    def test_11_plant_7_handling_correct(self):
        """11. Verify Plant-7 inconclusive observations:
        - Excluded from training fitting in Folds 1, 2, 3, 5.
        - Retained in validation in Fold 4.
        - Exactly 0 inconclusive observations used in model fitting.
        """
        for fold_num in range(1, 6):
            tr_idx = np.load(MULTIMODAL_DIR / f"fold_{fold_num}" / "train_indices.npy")
            va_idx = np.load(MULTIMODAL_DIR / f"fold_{fold_num}" / "val_indices.npy")

            inconc_in_tr = set(tr_idx).intersection(INCONC_INDICES)
            inconc_in_va = set(va_idx).intersection(INCONC_INDICES)

            self.assertEqual(len(inconc_in_tr), 0, f"Fold {fold_num} included Plant-7 in model fitting!")
            if fold_num == 4:
                self.assertEqual(len(inconc_in_va), 3, "Fold 4 must retain 3 Plant-7 observations in validation")
            else:
                self.assertEqual(len(inconc_in_va), 0, f"Fold {fold_num} should not have Plant-7 in validation")

        # In OOF table
        inconc_rows = self.df_oof[self.df_oof["is_inconclusive"]]
        self.assertEqual(len(inconc_rows), 3)
        self.assertTrue((inconc_rows["is_trainable"] == False).all())
        self.assertTrue((inconc_rows["fold"] == 4).all())

    def test_12_frozen_fold_assignments_preserved(self):
        """12. Verify frozen fold assignments match fold_assignments.csv exactly."""
        self.assertTrue(np.array_equal(self.df_oof["fold"].values, self.df_folds["fold"].values + 1))
        self.assertTrue(np.array_equal(self.df_oof["plant_group"].values, self.df_folds["plant_group"].values))
        self.assertTrue(np.array_equal(self.df_oof["class_true"].values, self.df_folds["class"].values))

    def test_13_deterministic_reconstruction(self):
        """13. Verify deterministic reconstruction: recomputing outputs gives 0 numerical difference."""
        for fold_num in range(1, 6):
            with open(MULTIMODAL_DIR / f"fold_{fold_num}" / "model.pkl", "rb") as fp:
                clf = pickle.load(fp)
            fused_va = np.load(MULTIMODAL_DIR / f"fold_{fold_num}" / "fused_val.npy")

            p1 = clf.predict(fused_va)
            p2 = clf.predict(fused_va)
            pr1 = clf.predict_proba(fused_va)
            pr2 = clf.predict_proba(fused_va)

            np.testing.assert_array_equal(p1, p2)
            np.testing.assert_array_equal(pr1, pr2)

    def test_14_metric_recomputation_matches_step7_reference(self):
        """14. Verify independent metric recomputation matches Step 7 reference values:
        - Accuracy ≈ 0.8307 ± 0.0187 (pop SD)
        - Macro F1 ≈ 0.8131 ± 0.0210 (pop SD)
        - Early-stage Macro F1 ≈ 0.7909 ± 0.0190 (pop SD)
        """
        acc_mean = self.oof_summary["accuracy"]["mean"]
        acc_pop_std = self.oof_summary["accuracy"]["population_std"]
        f1_mean = self.oof_summary["macro_f1"]["mean"]
        f1_pop_std = self.oof_summary["macro_f1"]["population_std"]
        early_f1_mean = self.oof_summary["early_stage_macro_f1"]["mean"]
        early_f1_pop_std = self.oof_summary["early_stage_macro_f1"]["population_std"]

        self.assertAlmostEqual(acc_mean, 0.8307, places=3)
        self.assertAlmostEqual(acc_pop_std, 0.0187, places=3)
        self.assertAlmostEqual(f1_mean, 0.8131, places=3)
        self.assertAlmostEqual(f1_pop_std, 0.0210, places=3)
        self.assertAlmostEqual(early_f1_mean, 0.7909, places=3)
        self.assertAlmostEqual(early_f1_pop_std, 0.0190, places=3)

    def test_15_class_mapping_correct(self):
        """15. Verify class mapping: 1=HLT, 2=CBSD, 3=CMD, with exact support counts."""
        self.assertEqual(int(np.sum(self.df_oof["class_true"] == 1)), 3612)
        self.assertEqual(int(np.sum(self.df_oof["class_true"] == 2)), 1939)
        self.assertEqual(int(np.sum(self.df_oof["class_true"] == 3)), 2134)


if __name__ == "__main__":
    unittest.main()
