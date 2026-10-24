"""
tests/test_step3_snv.py

Step 3 Unit & Integration Tests: Standard Normal Variate (SNV) Preprocessing.
Covers all 10 Step 3 requirements:
1. SNV output shape.
2. Per-row mean approximately zero.
3. Per-row standard deviation approximately one.
4. B/G row alignment unchanged.
5. Number of observations remains 7,685.
6. Number of spectral channels remains 3,648 per channel.
7. Concatenated B+G representation has 7,296 features.
8. Zero values are retained in the input and are not imputed.
9. No labels or grouping columns are modified.
10. Deterministic output for repeated execution.
Additional: Zero-variance error detection.
"""

import os
import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.preprocessing.preprocess import (
    load_and_align_datasets,
    resolve_label_conflicts,
    snv,
    apply_snv
)

RAW_DIR = Path("D:/Cassava Research/Cassava_Cleaned")
CONFLICTS_CSV = RAW_DIR / "class_label_conflicts_for_review.csv"


class TestStep3SNVPreprocessing(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.has_raw_data = RAW_DIR.exists()
        if cls.has_raw_data:
            cls.df_aligned, cls.df_g_matched, cls.wave_b, cls.wave_g = load_and_align_datasets(str(RAW_DIR))
            cls.df_cohort = resolve_label_conflicts(cls.df_aligned, str(CONFLICTS_CSV))
            cls.X_b_raw = cls.df_cohort[cls.wave_b].values.astype(np.float64)
            cls.X_g_raw = cls.df_g_matched[cls.wave_g].values.astype(np.float64)
            cls.X_b_snv = snv(cls.X_b_raw)
            cls.X_g_snv = snv(cls.X_g_raw)
            cls.X_bg_snv = np.hstack([cls.X_b_snv, cls.X_g_snv])

    def setUp(self):
        if not self.has_raw_data:
            self.skipTest(f"Raw dataset not found at {RAW_DIR}")

    def test_01_snv_output_shapes(self):
        """1. Verify SNV output shapes: (7685, 3648) for B, (7685, 3648) for G."""
        self.assertEqual(self.X_b_snv.shape, (7685, 3648))
        self.assertEqual(self.X_g_snv.shape, (7685, 3648))

        # Test arbitrary 2D shape support
        dummy = np.random.RandomState(42).randn(15, 3648)
        dummy_snv = snv(dummy)
        self.assertEqual(dummy_snv.shape, (15, 3648))

    def test_02_per_row_mean_approximately_zero(self):
        """2. Verify per-row mean of transformed spectra is approximately zero."""
        tol = 1e-6
        b_row_means = np.mean(self.X_b_snv, axis=1)
        g_row_means = np.mean(self.X_g_snv, axis=1)

        b_max_abs_mean = np.max(np.abs(b_row_means))
        g_max_abs_mean = np.max(np.abs(g_row_means))

        self.assertLess(b_max_abs_mean, tol, f"Blue max abs mean {b_max_abs_mean} exceeds {tol}")
        self.assertLess(g_max_abs_mean, tol, f"Green max abs mean {g_max_abs_mean} exceeds {tol}")

        # Zero tolerance failures
        self.assertEqual(np.sum(np.abs(b_row_means) > tol), 0)
        self.assertEqual(np.sum(np.abs(g_row_means) > tol), 0)

    def test_03_per_row_std_approximately_one(self):
        """3. Verify per-row standard deviation of transformed spectra is approximately one."""
        tol = 1e-6
        b_row_stds = np.std(self.X_b_snv, axis=1)
        g_row_stds = np.std(self.X_g_snv, axis=1)

        b_max_std_err = np.max(np.abs(b_row_stds - 1.0))
        g_max_std_err = np.max(np.abs(g_row_stds - 1.0))

        self.assertLess(b_max_std_err, tol, f"Blue max std deviation {b_max_std_err} exceeds {tol}")
        self.assertLess(g_max_std_err, tol, f"Green max std deviation {g_max_std_err} exceeds {tol}")

        # Zero tolerance failures
        self.assertEqual(np.sum(np.abs(b_row_stds - 1.0) > tol), 0)
        self.assertEqual(np.sum(np.abs(g_row_stds - 1.0) > tol), 0)

    def test_04_bg_row_alignment_unchanged(self):
        """4. Verify Blue/Green row alignment remains 100% matched and unchanged."""
        np.testing.assert_array_equal(
            self.df_cohort['join_key'].values,
            self.df_g_matched['join_key'].values
        )
        self.assertEqual(len(self.df_cohort), len(self.df_g_matched))
        # Ensure row indexing maps 1-to-1
        self.assertEqual(self.X_b_snv.shape[0], self.X_g_snv.shape[0])

    def test_05_observation_count_remains_7685(self):
        """5. Verify number of observations remains exactly 7,685."""
        self.assertEqual(self.X_b_snv.shape[0], 7685)
        self.assertEqual(self.X_g_snv.shape[0], 7685)
        self.assertEqual(self.X_bg_snv.shape[0], 7685)
        self.assertEqual(len(self.df_cohort), 7685)

    def test_06_spectral_channels_count_3648(self):
        """6. Verify number of spectral channels remains exactly 3,648 per channel."""
        self.assertEqual(len(self.wave_b), 3648)
        self.assertEqual(len(self.wave_g), 3648)
        self.assertEqual(self.X_b_snv.shape[1], 3648)
        self.assertEqual(self.X_g_snv.shape[1], 3648)

    def test_07_concatenated_representation_7296(self):
        """7. Verify concatenated B+G representation has exactly 7,296 features."""
        self.assertEqual(self.X_bg_snv.shape, (7685, 7296))
        # First 3,648 columns are Blue SNV; next 3,648 columns are Green SNV
        np.testing.assert_array_equal(self.X_bg_snv[:, :3648], self.X_b_snv)
        np.testing.assert_array_equal(self.X_bg_snv[:, 3648:], self.X_g_snv)

    def test_08_zeros_retained_not_imputed(self):
        """8. Verify zero values are retained in raw input and not imputed before SNV."""
        b_zeros = np.sum(self.X_b_raw == 0)
        g_zeros = np.sum(self.X_g_raw == 0)

        # Verified zero counts in raw sensor readings
        self.assertEqual(b_zeros, 1337842)
        self.assertEqual(g_zeros, 1248977)

        # Raw zeros are retained, not replaced with NaN or imputed
        self.assertFalse(np.isnan(self.X_b_raw).any())
        self.assertFalse(np.isnan(self.X_g_raw).any())

    def test_09_no_labels_or_grouping_columns_modified(self):
        """9. Verify no labels or grouping columns are modified by SNV preprocessing."""
        # Class distribution strictly matches Step 2 adjudicated targets
        cls_counts = self.df_cohort['class'].value_counts().to_dict()
        self.assertEqual(cls_counts[1], 3612)  # HLT
        self.assertEqual(cls_counts[2], 1939)  # CBSD
        self.assertEqual(cls_counts[3], 2134)  # CMD

        # Trainable counts
        self.assertEqual(self.df_cohort['is_trainable'].sum(), 7682)
        self.assertEqual((~self.df_cohort['is_trainable']).sum(), 3)

        # Physical macro plant groups count
        self.assertEqual(self.df_cohort['plant_group'].nunique(), 59)

        # Audit flags
        self.assertEqual(self.df_cohort['conflict_flag'].sum(), 30)

    def test_10_deterministic_reproducibility(self):
        """10. Verify deterministic output for repeated execution."""
        X_b_snv_second = snv(self.X_b_raw)
        X_g_snv_second = snv(self.X_g_raw)

        np.testing.assert_array_equal(self.X_b_snv, X_b_snv_second)
        np.testing.assert_array_equal(self.X_g_snv, X_g_snv_second)

    def test_11_zero_variance_error_handling(self):
        """Verify SNV raises ValueError on zero-variance spectra without inventing values."""
        flat_spectrum = np.ones((3, 3648), dtype=np.float64) * 42.0
        with self.assertRaises(ValueError) as ctx:
            snv(flat_spectrum)
        self.assertIn("Zero variance detected", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
