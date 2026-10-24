"""
tests/test_step6_image_features.py

Unit and integration tests for Step 6: Leakage-Safe Handcrafted Image Feature Extraction.

Validates all Step 6 constraints:
1. Exactly 7,685 images processed.
2. Exactly 56 features.
3. Raw feature matrix shape = (7685, 56).
4. No missing images on disk.
5. No NaN values in raw or standardized matrices.
6. No Inf values in raw or standardized matrices.
7. Exact row/index alignment across metadata, folds, and features.
8. Exact image_name alignment across metadata and folds.
9. Feature names count = 56 and matching descriptor list.
10. No class/metadata leakage into feature construction.
11. Exact frozen Step-4 folds reused.
12. StandardScaler fitted independently per fold.
13. Validation rows never influence scaler fitting (zero leakage).
14. Plant-7 inconclusive rows never influence scaler fitting.
15. Fold-specific transformed dimensions = 56.
16. Saved artifacts reload correctly.
17. Repeated extraction is deterministic.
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

from src.preprocessing.preprocess import letterbox_image
from src.features.extract_features import (
    extract_visual_descriptors,
    get_visual_feature_names,
    VISUAL_FEATURE_NAMES_56
)

DATA_DIR = REPO_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
IMAGE_FEATURES_DIR = PROCESSED_DIR / "image_features"
COHORT_CSV = PROCESSED_DIR / "cohort_metadata.csv"
FOLD_CSV = PROCESSED_DIR / "fold_assignments.csv"
RAW_FEATURES_NPY = IMAGE_FEATURES_DIR / "image_features_raw.npy"
META_CSV = IMAGE_FEATURES_DIR / "image_features_metadata.csv"
NAMES_JSON = IMAGE_FEATURES_DIR / "feature_names.json"
SUMMARY_CSV = IMAGE_FEATURES_DIR / "image_features_fold_summary.csv"


class TestStep6ImageFeatures(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.has_cohort = COHORT_CSV.exists()
        cls.has_folds = FOLD_CSV.exists()
        cls.has_artifacts = (
            RAW_FEATURES_NPY.exists() and
            META_CSV.exists() and
            NAMES_JSON.exists() and
            SUMMARY_CSV.exists()
        )

        if cls.has_cohort:
            cls.df_cohort = pd.read_csv(COHORT_CSV)
        if cls.has_folds:
            cls.df_folds = pd.read_csv(FOLD_CSV)
        if cls.has_artifacts:
            cls.X_raw = np.load(RAW_FEATURES_NPY)
            cls.df_meta = pd.read_csv(META_CSV)
            with open(NAMES_JSON, "r", encoding="utf-8") as f:
                cls.feature_names = json.load(f)
            cls.df_summary = pd.read_csv(SUMMARY_CSV)
            cls.inconc_indices = {5610, 5611, 5612}

    def setUp(self):
        if not (self.has_cohort and self.has_folds and self.has_artifacts):
            self.skipTest("Step 6 artifacts or prerequisite files missing.")

    def test_01_exactly_7685_images_processed(self):
        """1. Verify exactly 7,685 images are processed."""
        self.assertEqual(len(self.X_raw), 7685)
        self.assertEqual(len(self.df_meta), 7685)
        self.assertEqual(len(self.df_cohort), 7685)

    def test_02_exactly_56_features(self):
        """2. Verify exactly 56 features in raw and scaled matrices."""
        self.assertEqual(self.X_raw.shape[1], 56)
        self.assertEqual(len(self.feature_names), 56)
        for fold_num in range(1, 6):
            tr_feats = np.load(IMAGE_FEATURES_DIR / f"fold_{fold_num}" / "train_image_features.npy")
            va_feats = np.load(IMAGE_FEATURES_DIR / f"fold_{fold_num}" / "val_image_features.npy")
            self.assertEqual(tr_feats.shape[1], 56)
            self.assertEqual(va_feats.shape[1], 56)

    def test_03_raw_feature_matrix_shape(self):
        """3. Verify raw feature matrix shape is strictly (7685, 56)."""
        self.assertEqual(self.X_raw.shape, (7685, 56))

    def test_04_no_missing_images(self):
        """4. Verify all 7,685 referenced images exist on disk."""
        missing = [p for p in self.df_cohort["resolved_image_path"] if not os.path.exists(p)]
        self.assertEqual(len(missing), 0, f"Found {len(missing)} missing images!")

    def test_05_no_nan(self):
        """5. Verify zero NaN values across raw and all fold-wise matrices."""
        self.assertEqual(np.isnan(self.X_raw).sum(), 0)
        for fold_num in range(1, 6):
            tr = np.load(IMAGE_FEATURES_DIR / f"fold_{fold_num}" / "train_image_features.npy")
            va = np.load(IMAGE_FEATURES_DIR / f"fold_{fold_num}" / "val_image_features.npy")
            self.assertFalse(np.isnan(tr).any())
            self.assertFalse(np.isnan(va).any())

    def test_06_no_inf(self):
        """6. Verify zero Inf values across raw and all fold-wise matrices."""
        self.assertEqual(np.isinf(self.X_raw).sum(), 0)
        for fold_num in range(1, 6):
            tr = np.load(IMAGE_FEATURES_DIR / f"fold_{fold_num}" / "train_image_features.npy")
            va = np.load(IMAGE_FEATURES_DIR / f"fold_{fold_num}" / "val_image_features.npy")
            self.assertFalse(np.isinf(tr).any())
            self.assertFalse(np.isinf(va).any())

    def test_07_exact_row_index_alignment(self):
        """7. Verify exact row/index alignment across metadata, cohort, and folds."""
        self.assertTrue((self.df_meta["row_index"] == np.arange(7685)).all())
        self.assertTrue((self.df_meta["row_index"] == self.df_folds["row_index"]).all())
        self.assertTrue((self.df_meta["row_index"] == self.df_cohort.index).all())

    def test_08_exact_image_name_alignment(self):
        """8. Verify exact image_name alignment with zero mismatch."""
        self.assertTrue((self.df_meta["image_name"] == self.df_cohort["image_name"]).all())
        self.assertTrue((self.df_meta["image_name"] == self.df_folds["image_name"]).all())

    def test_09_feature_names_count_and_uniqueness(self):
        """9. Verify feature names count = 56, matching code definition and strictly unique."""
        expected_names = get_visual_feature_names()
        self.assertEqual(len(self.feature_names), 56)
        self.assertEqual(self.feature_names, expected_names)
        self.assertEqual(len(set(self.feature_names)), 56)

    def test_10_no_class_or_metadata_leakage(self):
        """10. Verify no metadata or class labels leak into visual descriptors."""
        # 1. extract_visual_descriptors signature only accepts letterbox_rgb array
        import inspect
        sig = inspect.signature(extract_visual_descriptors)
        param_names = list(sig.parameters.keys())
        self.assertEqual(param_names, ["letterboxed_rgb"])

        # 2. Feature names contain no metadata column names
        forbidden = ["class", "expert_score", "chemical_test", "treatment_group", "plant", "variety", "week"]
        for f_name in self.feature_names:
            for forb in forbidden:
                self.assertNotIn(forb, f_name)

    def test_11_exact_frozen_step4_folds_reused(self):
        """11. Verify exact frozen Step-4 folds were reused."""
        self.assertTrue((self.df_meta["fold"] == self.df_folds["fold"]).all())
        self.assertTrue((self.df_meta["fold_1indexed"] == self.df_folds["fold_1indexed"]).all())
        self.assertEqual(self.df_summary["total_train_rows"].tolist(), [6144, 6221, 6134, 6125, 6116])
        self.assertEqual(self.df_summary["val_rows"].tolist(), [1541, 1464, 1551, 1560, 1569])

    def test_12_standard_scaler_fitted_independently_per_fold(self):
        """12. Verify StandardScaler was fitted independently inside each fold."""
        scalers = []
        for fold_num in range(1, 6):
            with open(IMAGE_FEATURES_DIR / f"fold_{fold_num}" / "scaler.pkl", "rb") as f:
                s = pickle.load(f)
            scalers.append(s)

        # Check all scalers have distinct means and variances
        for i in range(len(scalers)):
            for j in range(i + 1, len(scalers)):
                self.assertFalse(np.array_equal(scalers[i].mean_, scalers[j].mean_))
                self.assertFalse(np.array_equal(scalers[i].scale_, scalers[j].scale_))

    def test_13_validation_rows_never_influence_scaler_fitting(self):
        """13. Verify validation rows are strictly disjoint from scaler fitting rows."""
        for fold_num in range(1, 6):
            fold_dir = IMAGE_FEATURES_DIR / f"fold_{fold_num}"
            tr_idx = np.load(fold_dir / "train_indices.npy")
            va_idx = np.load(fold_dir / "val_indices.npy")

            overlap = set(tr_idx).intersection(set(va_idx))
            self.assertEqual(len(overlap), 0, f"Fold {fold_num} has {len(overlap)} overlapping rows!")

            # Verify scaler mean_ matches exact training slice
            with open(fold_dir / "scaler.pkl", "rb") as f:
                scaler = pickle.load(f)
            expected_mean = np.mean(self.X_raw[tr_idx], axis=0)
            self.assertTrue(np.allclose(scaler.mean_, expected_mean, atol=1e-5))

    def test_14_plant7_rows_never_influence_scaler_fitting(self):
        """14. ABSOLUTE INVARIANT: The 3 inconclusive Plant-7 rows must never be in scaler fitting."""
        for fold_num in range(1, 6):
            fold_dir = IMAGE_FEATURES_DIR / f"fold_{fold_num}"
            tr_idx = set(np.load(fold_dir / "train_indices.npy").tolist())
            leak = self.inconc_indices.intersection(tr_idx)
            self.assertEqual(
                len(leak), 0,
                f"Fold {fold_num} included inconclusive Plant-7 rows in scaler fitting: {leak}"
            )

        # In Fold 4, Plant 7 is in validation, so excluded_inconclusive_rows is 0.
        # In Folds 1, 2, 3, 5, excluded_inconclusive_rows is 3.
        self.assertEqual(
            self.df_summary["excluded_inconclusive_rows"].tolist(),
            [3, 3, 3, 0, 3]
        )
        self.assertEqual(
            self.df_summary["trainable_scaler_rows"].tolist(),
            [6141, 6218, 6131, 6125, 6113]
        )

    def test_15_fold_specific_transformed_dimensions(self):
        """15. Verify all fold-specific transformed arrays have exactly 56 features."""
        for fold_num in range(1, 6):
            tr = np.load(IMAGE_FEATURES_DIR / f"fold_{fold_num}" / "train_image_features.npy")
            va = np.load(IMAGE_FEATURES_DIR / f"fold_{fold_num}" / "val_image_features.npy")
            self.assertEqual(tr.shape[1], 56)
            self.assertEqual(va.shape[1], 56)

    def test_16_saved_artifacts_reload_correctly(self):
        """16. Verify all saved files exist on disk and reload cleanly."""
        self.assertTrue(RAW_FEATURES_NPY.exists())
        self.assertTrue(META_CSV.exists())
        self.assertTrue(NAMES_JSON.exists())
        self.assertTrue(SUMMARY_CSV.exists())

        for fold_num in range(1, 6):
            fold_dir = IMAGE_FEATURES_DIR / f"fold_{fold_num}"
            for fname in ["scaler.pkl", "train_image_features.npy", "val_image_features.npy", "train_indices.npy", "val_indices.npy", "metrics.json"]:
                self.assertTrue((fold_dir / fname).exists(), f"Missing {fold_dir / fname}")

    def test_17_repeated_extraction_is_deterministic(self):
        """17. Verify feature extraction and scaling are deterministic."""
        sample_path = self.df_cohort["resolved_image_path"].iloc[0]
        lbox = letterbox_image(sample_path, target_size=(384, 384))
        f1 = extract_visual_descriptors(lbox)
        f2 = extract_visual_descriptors(lbox)
        self.assertTrue(np.array_equal(f1, f2))
        self.assertTrue(np.allclose(f1, self.X_raw[0], atol=1e-5))


if __name__ == "__main__":
    unittest.main()
