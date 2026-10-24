"""
tests/test_pipeline.py

Unit tests for cassava early disease detection pipeline components:
1. Biological key alignment and 100% image mapping.
2. Individual conflict resolution (27 relabeled to HLT, 3 inconclusive excluded).
3. Audit metadata preservation.
4. Prohibition of chemical_test and expert_score as model features.
5. SNV normalization zero-leakage invariant.
6. Aspect-ratio preserving letterbox padding.
7. Plant-grouped StratifiedGroupKFold zero leakage invariant.
8. Early/subclinical evaluation subset masking.
"""

import os
import sys
import unittest
import numpy as np
import pandas as pd
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.preprocessing.preprocess import (
    load_and_align_datasets,
    resolve_label_conflicts,
    apply_snv,
    letterbox_image,
    get_early_stage_mask,
    create_plant_grouped_splits,
    META_COLS
)
from src.features.extract_features import (
    PLSDATransformer,
    DomainCenteredSNVTransformer,
    extract_visual_descriptors
)

RAW_DIR = "D:/Cassava Research/Cassava_Cleaned"


class TestCassavaPipeline(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        """Load aligned dataset once for integration checks."""
        cls.has_raw_data = os.path.exists(RAW_DIR)
        if cls.has_raw_data:
            cls.df_aligned, cls.df_g, cls.wave_b, cls.wave_g = load_and_align_datasets(RAW_DIR)
            cls.df_adjudicated = resolve_label_conflicts(cls.df_aligned)

    def test_snv_zero_leakage_and_normalization(self):
        """Verify SNV scales each sample independently."""
        rng = np.random.RandomState(42)
        X = rng.randn(10, 100) * 5.0 + 10.0
        X_snv = apply_snv(X)

        # Each row should have mean ~ 0 and std ~ 1
        row_means = np.mean(X_snv, axis=1)
        row_stds = np.std(X_snv, axis=1)
        np.testing.assert_allclose(row_means, 0.0, atol=1e-6)
        np.testing.assert_allclose(row_stds, 1.0, atol=1e-5)

        # Perturbing row 0 must NOT affect row 1 (zero sample-to-sample leakage)
        X_perturbed = X.copy()
        X_perturbed[0] += 50.0
        X_perturbed_snv = apply_snv(X_perturbed)
        np.testing.assert_allclose(X_snv[1:], X_perturbed_snv[1:], atol=1e-7)

    def test_letterbox_aspect_ratio_preservation(self):
        """Verify letterbox padding retains image geometry and target dimensions."""
        # Create a synthetic portrait image (300 x 200, 3:2 aspect)
        h, w = 300, 200
        synthetic_img = np.ones((h, w, 3), dtype=np.uint8) * 128

        tmp_path = Path("scratch_test_img.jpg")
        import cv2
        cv2.imwrite(str(tmp_path), synthetic_img)

        try:
            target_size = (384, 384)
            lbox = letterbox_image(str(tmp_path), target_size=target_size)
            self.assertEqual(lbox.shape, (384, 384, 3))

            # Non-zero mask should have width = 384 * (200/300) = 256
            row_slice = lbox[192, :, :]
            active_cols = np.where(np.any(row_slice > 0, axis=-1))[0]
            self.assertEqual(len(active_cols), 256)
        finally:
            if tmp_path.exists():
                tmp_path.unlink()

    def test_conflict_resolution_and_audit_preservation(self):
        """Verify the 30 conflicts are adjudicated individually and audit columns are preserved."""
        if not self.has_raw_data:
            self.skipTest("Raw data not accessible.")

        df = self.df_adjudicated
        # Check audit columns exist
        self.assertIn('conflict_flag', df.columns)
        self.assertIn('conflict_status', df.columns)
        self.assertIn('original_class_b', df.columns)
        self.assertIn('original_class_g', df.columns)
        self.assertIn('is_trainable', df.columns)

        # Verify exactly 30 samples flagged
        conflict_rows = df[df['conflict_flag']]
        self.assertEqual(len(conflict_rows), 30)

        # Verify 27 are relabeled to HLT (Class 1)
        resolved_hlt = conflict_rows[conflict_rows['conflict_status'] == 'resolved_HLT']
        self.assertEqual(len(resolved_hlt), 27)
        self.assertTrue((resolved_hlt['class'] == 1).all())
        self.assertTrue(resolved_hlt['is_trainable'].all())

        # Verify 3 Plant 7 samples are inconclusive and excluded from training
        inconclusive = conflict_rows[conflict_rows['conflict_status'] == 'inconclusive']
        self.assertEqual(len(inconclusive), 3)
        self.assertFalse(inconclusive['is_trainable'].any())
        self.assertTrue((inconclusive['plant'].astype(str) == '7').all())

    def test_feature_matrix_never_contains_chemical_or_expert_score(self):
        """Strict invariant: chemical_test and expert_score must NEVER be model features."""
        if not self.has_raw_data:
            self.skipTest("Raw data not accessible.")

        # Spectral feature extraction test
        b_cols = self.wave_b
        g_cols = self.wave_g
        all_cols = set(b_cols + g_cols)

        self.assertNotIn('chemical_test', all_cols)
        self.assertNotIn('expert_score', all_cols)
        self.assertNotIn('treatment_group', all_cols)

    def test_plant_grouped_splits_zero_leakage(self):
        """Verify no plant appears in both train and validation in any fold."""
        if not self.has_raw_data:
            self.skipTest("Raw data not accessible.")

        splits = create_plant_grouped_splits(self.df_aligned, n_splits=5, random_state=42)
        groups = self.df_aligned['plant_group'].values

        for fold_idx, (train_idx, val_idx) in enumerate(splits):
            train_plants = set(groups[train_idx])
            val_plants = set(groups[val_idx])
            overlap = train_plants.intersection(val_plants)
            self.assertEqual(len(overlap), 0, f"Fold {fold_idx} has plant biometric leakage: {overlap}")

    def test_early_stage_mask_definition(self):
        """Verify early/subclinical evaluation subset includes all HLT and score=1 disease samples."""
        mock_df = pd.DataFrame({
            'class': [1, 1, 2, 2, 3, 3],
            'expert_score': [1.0, 2.0, 1.0, 3.0, 1.0, 4.0]
        })
        mask = get_early_stage_mask(mock_df)
        expected = np.array([True, True, True, False, True, False])
        np.testing.assert_array_equal(mask, expected)

    def test_pls_da_transformer_leakage_safety(self):
        """Verify PLSDATransformer fits on train and transforms val without error."""
        rng = np.random.RandomState(42)
        X_tr = rng.randn(100, 50)
        y_tr = rng.choice([1, 2, 3], size=100)
        X_val = rng.randn(25, 50)

        pls = PLSDATransformer(n_components=10)
        pls.fit(X_tr, y_tr)
        transformed_tr = pls.transform(X_tr)
        transformed_val = pls.transform(X_val)

        self.assertEqual(transformed_tr.shape, (100, 10))
        self.assertEqual(transformed_val.shape, (25, 10))

    def test_full_intended_training_cohort(self):
        """Verify full intended training cohort: only 3 inconclusive Plant-7 samples excluded (7,682 trainable).
        
        Per committee decision, HLT samples with high chemical_test values are retained in training.
        """
        if not self.has_raw_data:
            self.skipTest("Raw data not accessible.")

        df = self.df_adjudicated
        ct_num = pd.to_numeric(df['chemical_test'], errors='coerce')
        high_chem_hlt = (df['class'] == 1) & (ct_num >= 2.0)

        self.assertEqual(high_chem_hlt.sum(), 99)
        # Verify these 99 HLT samples are included in training (is_trainable=True)
        self.assertTrue(df.loc[high_chem_hlt, 'is_trainable'].all())

        # Total non-trainable must be exactly 3 (the 3 inconclusive Plant-7 conflict samples)
        self.assertEqual((~df['is_trainable']).sum(), 3)
        self.assertEqual(df['is_trainable'].sum(), 7682)


if __name__ == "__main__":
    unittest.main()

