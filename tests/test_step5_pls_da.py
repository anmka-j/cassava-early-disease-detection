"""
tests/test_step5_pls_da.py

Step 5 Unit & Integration Tests: Leakage-Safe Fold-wise PLS-DA (20 Components).
Covers all Step 5 testing requirements:
1. Exactly 5 frozen folds are used.
2. Exactly 20 PLS components.
3. scale=True.
4. PLS is fitted independently per fold.
5. Validation rows are never used for fitting.
6. The 3 Plant-7 rows are never included in PLS fitting.
7. Correct trainable fitting-row counts.
8. Output dimensionality is strictly 20.
9. Correct validation-row coverage.
10. No NaN/infinite values in latent representations or predictions.
11. Saved artifacts reload correctly from disk.
12. Reproducibility.
"""

import os
import sys
import json
import pickle
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

PROCESSED_DIR = REPO_ROOT / "data" / "processed"
PLS_DA_DIR = PROCESSED_DIR / "pls_da"
FOLD_CSV = PROCESSED_DIR / "fold_assignments.csv"
FOLD_JSON = PROCESSED_DIR / "fold_assignments.json"
SUMMARY_CSV = PLS_DA_DIR / "pls_da_fold_summary.csv"
SUMMARY_JSON = PLS_DA_DIR / "pls_da_summary.json"


class TestStep5PLSDA(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.has_fold_data = FOLD_CSV.exists()
        cls.has_pls_artifacts = SUMMARY_CSV.exists() and SUMMARY_JSON.exists()
        if cls.has_fold_data:
            cls.df_assign = pd.read_csv(FOLD_CSV)
            cls.inconc_indices = set(cls.df_assign.index[~cls.df_assign['is_trainable']].tolist())

        if cls.has_pls_artifacts:
            cls.df_summary = pd.read_csv(SUMMARY_CSV)
            with open(SUMMARY_JSON, 'r', encoding='utf-8') as f:
                cls.summary_json = json.load(f)

    def setUp(self):
        if not self.has_fold_data:
            self.skipTest(f"Fold assignments not found at {FOLD_CSV}")

    def test_01_exactly_five_frozen_folds_used(self):
        """1. Verify exactly 5 frozen folds from Step 4 are used."""
        self.assertEqual(self.df_assign['fold'].nunique(), 5)
        if self.has_pls_artifacts:
            self.assertEqual(len(self.df_summary), 5)
            self.assertEqual(self.df_summary['fold_1indexed'].tolist(), [1, 2, 3, 4, 5])

    def test_02_exactly_twenty_pls_components(self):
        """2. Verify exactly 20 PLS components are specified and configured."""
        if not self.has_pls_artifacts:
            self.skipTest("PLS artifacts not generated yet.")

        self.assertTrue((self.df_summary['n_components'] == 20).all())
        for fold_num in range(1, 6):
            model_path = PLS_DA_DIR / f"fold_{fold_num}" / "pls_model.pkl"
            with open(model_path, 'rb') as f:
                model = pickle.load(f)
            self.assertEqual(model.n_components, 20)

    def test_03_scale_is_true(self):
        """3. Verify scale=True is set on all PLSRegression models."""
        if not self.has_pls_artifacts:
            self.skipTest("PLS artifacts not generated yet.")

        for fold_num in range(1, 6):
            model_path = PLS_DA_DIR / f"fold_{fold_num}" / "pls_model.pkl"
            with open(model_path, 'rb') as f:
                model = pickle.load(f)
            self.assertTrue(model.scale)

    def test_04_independent_models_per_fold(self):
        """4. Verify each fold model was fitted independently (distinct model weights)."""
        if not self.has_pls_artifacts:
            self.skipTest("PLS artifacts not generated yet.")

        rotations = []
        for fold_num in range(1, 6):
            model_path = PLS_DA_DIR / f"fold_{fold_num}" / "pls_model.pkl"
            with open(model_path, 'rb') as f:
                model = pickle.load(f)
            rotations.append(model.x_rotations_)

        # Verify no two folds have identical x_rotations_
        for i in range(len(rotations)):
            for j in range(i + 1, len(rotations)):
                self.assertFalse(
                    np.array_equal(rotations[i], rotations[j]),
                    f"Fold {i+1} and Fold {j+1} have identical weights!"
                )

    def test_05_validation_rows_never_used_for_fitting(self):
        """5. Verify zero leakage: fitting rows and validation rows are strictly disjoint."""
        if not self.has_pls_artifacts:
            self.skipTest("PLS artifacts not generated yet.")

        for fold_num in range(1, 6):
            fold_dir = PLS_DA_DIR / f"fold_{fold_num}"
            tr_idx = np.load(fold_dir / "train_indices.npy")
            va_idx = np.load(fold_dir / "val_indices.npy")

            overlap = set(tr_idx).intersection(set(va_idx))
            self.assertEqual(
                len(overlap), 0,
                f"Fold {fold_num} has {len(overlap)} overlapping fitting and validation rows!"
            )

    def test_06_plant7_inconclusive_never_in_pls_fitting(self):
        """6. ABSOLUTE INVARIANT: The 3 inconclusive Plant-7 rows must never be in PLS fitting."""
        if not self.has_pls_artifacts:
            self.skipTest("PLS artifacts not generated yet.")

        expected_inconc = {5610, 5611, 5612}
        self.assertEqual(self.inconc_indices, expected_inconc)

        for fold_num in range(1, 6):
            fold_dir = PLS_DA_DIR / f"fold_{fold_num}"
            tr_idx = set(np.load(fold_dir / "train_indices.npy").tolist())

            leak = self.inconc_indices.intersection(tr_idx)
            self.assertEqual(
                len(leak), 0,
                f"Fold {fold_num} included inconclusive Plant-7 rows in PLS fitting: {leak}"
            )

    def test_07_correct_trainable_fitting_row_counts(self):
        """7. Verify exact trainable fitting row counts per fold."""
        if not self.has_pls_artifacts:
            self.skipTest("PLS artifacts not generated yet.")

        # Fold 1: 6144 - 3 = 6141
        # Fold 2: 6221 - 3 = 6218
        # Fold 3: 6134 - 3 = 6131
        # Fold 4: 6125 - 0 = 6125 (Plant 7 is in validation)
        # Fold 5: 6116 - 3 = 6113
        expected_fit_counts = [6141, 6218, 6131, 6125, 6113]
        actual_fit_counts = self.df_summary['train_fit_rows'].tolist()
        self.assertEqual(actual_fit_counts, expected_fit_counts)

        # Inconclusive exclusion count per fold
        expected_excluded = [3, 3, 3, 0, 3]
        actual_excluded = self.df_summary['excluded_inconclusive_rows'].tolist()
        self.assertEqual(actual_excluded, expected_excluded)

    def test_08_output_dimensionality_strictly_twenty(self):
        """8. Verify all generated latent matrices have exactly 20 columns."""
        if not self.has_pls_artifacts:
            self.skipTest("PLS artifacts not generated yet.")

        for fold_num in range(1, 6):
            fold_dir = PLS_DA_DIR / f"fold_{fold_num}"
            X_tr = np.load(fold_dir / "train_pls.npy")
            X_va = np.load(fold_dir / "val_pls.npy")

            self.assertEqual(X_tr.shape[1], 20, f"Fold {fold_num} train PLS cols != 20")
            self.assertEqual(X_va.shape[1], 20, f"Fold {fold_num} val PLS cols != 20")

    def test_09_validation_row_coverage_exact(self):
        """9. Verify validation coverage: each of 7,685 rows validated exactly once."""
        if not self.has_pls_artifacts:
            self.skipTest("PLS artifacts not generated yet.")

        all_val_indices = []
        for fold_num in range(1, 6):
            va_idx = np.load(PLS_DA_DIR / f"fold_{fold_num}" / "val_indices.npy")
            all_val_indices.extend(va_idx.tolist())

        self.assertEqual(len(all_val_indices), 7685)
        self.assertEqual(len(set(all_val_indices)), 7685)
        self.assertEqual(sorted(all_val_indices), list(range(7685)))

    def test_10_no_nan_or_infinite_values(self):
        """10. Verify absence of NaN and Inf in all representations and predictions."""
        if not self.has_pls_artifacts:
            self.skipTest("PLS artifacts not generated yet.")

        for fold_num in range(1, 6):
            fold_dir = PLS_DA_DIR / f"fold_{fold_num}"
            X_tr = np.load(fold_dir / "train_pls.npy")
            X_va = np.load(fold_dir / "val_pls.npy")
            preds = np.load(fold_dir / "predictions.npy")

            self.assertFalse(np.isnan(X_tr).any())
            self.assertFalse(np.isinf(X_tr).any())
            self.assertFalse(np.isnan(X_va).any())
            self.assertFalse(np.isinf(X_va).any())
            self.assertFalse(np.isnan(preds).any())
            self.assertTrue(set(preds).issubset({1, 2, 3}))

    def test_11_saved_artifacts_reload_correctly(self):
        """11. Verify all saved fold artifacts exist, load, and have consistent metrics."""
        if not self.has_pls_artifacts:
            self.skipTest("PLS artifacts not generated yet.")

        for fold_num in range(1, 6):
            fold_dir = PLS_DA_DIR / f"fold_{fold_num}"
            for fname in ["pls_model.pkl", "train_pls.npy", "val_pls.npy", "train_indices.npy", "val_indices.npy", "predictions.npy", "metrics.json"]:
                self.assertTrue((fold_dir / fname).exists(), f"Missing {fname} in fold_{fold_num}")

            with open(fold_dir / "metrics.json", 'r', encoding='utf-8') as f:
                metrics = json.load(f)
            self.assertIn("accuracy", metrics)
            self.assertIn("macro_f1", metrics)
            self.assertIn("early_stage_macro_f1", metrics)
            self.assertGreater(metrics["accuracy"], 0.6)  # Sensible diagnostic baseline

    def test_12_reproducibility(self):
        """12. Verify that applying a saved model to identical input produces identical scores."""
        if not self.has_pls_artifacts:
            self.skipTest("PLS artifacts not generated yet.")

        fold_dir = PLS_DA_DIR / "fold_1"
        with open(fold_dir / "pls_model.pkl", 'rb') as f:
            model = pickle.load(f)

        val_idx = np.load(fold_dir / "val_indices.npy")
        X_va_saved = np.load(fold_dir / "val_pls.npy")

        X_bg = np.load(PROCESSED_DIR / "snv_bg.npy")
        X_va_recomputed = model.transform(X_bg[val_idx]).astype(np.float32)

        np.testing.assert_allclose(X_va_saved, X_va_recomputed, rtol=1e-5, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
