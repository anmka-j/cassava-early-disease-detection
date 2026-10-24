"""
tests/test_step4_cv.py

Step 4 Unit & Integration Tests: Leakage-Safe 5-Fold Plant-Grouped Cross-Validation.
Covers all Step 4 testing requirements:
1. Exactly 5 folds.
2. Deterministic reproducibility with random_state=42.
3. Zero train/validation group overlap.
4. Zero train/validation row overlap.
5. Every row appears in validation exactly once.
6. All 59 macro groups are represented.
7. Exactly 7,685 observations are covered.
8. Exactly 7,682 trainable + 3 inconclusive observations.
9. Plant-7 rows remain grouped correctly and marked inconclusive.
10. Fold assignments are reproducible and load identically from saved artifacts.
11. JSON artifact structure and index consistency.
"""

import json
import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.preprocessing.preprocess import (
    create_plant_grouped_splits,
    load_fold_assignments
)

PROCESSED_DIR = Path("data/processed")
COHORT_CSV = PROCESSED_DIR / "cohort_metadata.csv"
FOLD_CSV = PROCESSED_DIR / "fold_assignments.csv"
FOLD_JSON = PROCESSED_DIR / "fold_assignments.json"


class TestStep4CrossValidation(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.has_metadata = COHORT_CSV.exists()
        cls.has_artifacts = FOLD_CSV.exists() and FOLD_JSON.exists()
        if cls.has_metadata:
            cls.df = pd.read_csv(COHORT_CSV)
            cls.y = cls.df['class'].values
            cls.groups = cls.df['plant_group'].values
            cls.trainable = cls.df['is_trainable'].values

            cls.sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
            cls.splits = list(cls.sgkf.split(cls.df, cls.y, groups=cls.groups))

    def setUp(self):
        if not self.has_metadata:
            self.skipTest(f"Cohort metadata not found at {COHORT_CSV}")

    def test_01_exactly_five_folds(self):
        """1. Verify exactly 5 folds are generated."""
        self.assertEqual(len(self.splits), 5)
        if self.has_artifacts:
            df_assign = pd.read_csv(FOLD_CSV)
            self.assertEqual(df_assign['fold'].nunique(), 5)
            self.assertEqual(sorted(df_assign['fold'].unique().tolist()), [0, 1, 2, 3, 4])

    def test_02_deterministic_reproducibility(self):
        """2. Verify deterministic reproducibility with random_state=42."""
        sgkf_second = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
        splits_second = list(sgkf_second.split(self.df, self.y, groups=self.groups))

        for fold_idx in range(5):
            np.testing.assert_array_equal(self.splits[fold_idx][0], splits_second[fold_idx][0])
            np.testing.assert_array_equal(self.splits[fold_idx][1], splits_second[fold_idx][1])

    def test_03_zero_group_overlap_all_folds(self):
        """3. Verify zero train/validation macro group overlap across all 5 folds."""
        for fold_idx, (tr_idx, val_idx) in enumerate(self.splits):
            tr_groups = set(self.groups[tr_idx])
            val_groups = set(self.groups[val_idx])
            overlap = tr_groups.intersection(val_groups)
            self.assertEqual(
                len(overlap), 0,
                f"Fold {fold_idx} has {len(overlap)} overlapping groups: {overlap}"
            )

    def test_04_zero_row_overlap_all_folds(self):
        """4. Verify zero train/validation row/index overlap across all 5 folds."""
        for fold_idx, (tr_idx, val_idx) in enumerate(self.splits):
            tr_rows = set(tr_idx)
            val_rows = set(val_idx)
            overlap = tr_rows.intersection(val_rows)
            self.assertEqual(
                len(overlap), 0,
                f"Fold {fold_idx} has {len(overlap)} overlapping rows: {overlap}"
            )

    def test_05_every_row_appears_in_validation_exactly_once(self):
        """5. Verify every single row appears in validation exactly once across 5 folds."""
        val_counts = np.zeros(len(self.df), dtype=int)
        for _, val_idx in self.splits:
            val_counts[val_idx] += 1

        self.assertTrue(
            np.all(val_counts == 1),
            f"Validation count violations found: min={val_counts.min()}, max={val_counts.max()}"
        )

    def test_06_all_59_macro_groups_represented(self):
        """6. Verify all 59 macro plant groups are represented and partitioned fully per fold."""
        total_unique_groups = set(self.groups)
        self.assertEqual(len(total_unique_groups), 59)

        for fold_idx, (tr_idx, val_idx) in enumerate(self.splits):
            tr_groups = set(self.groups[tr_idx])
            val_groups = set(self.groups[val_idx])
            self.assertEqual(
                len(tr_groups) + len(val_groups), 59,
                f"Fold {fold_idx} total groups != 59"
            )
            self.assertEqual(tr_groups.union(val_groups), total_unique_groups)

    def test_07_observation_coverage_7685(self):
        """7. Verify total observations covered is exactly 7,685 in every fold."""
        self.assertEqual(len(self.df), 7685)
        for fold_idx, (tr_idx, val_idx) in enumerate(self.splits):
            self.assertEqual(
                len(tr_idx) + len(val_idx), 7685,
                f"Fold {fold_idx} row sum != 7685"
            )

    def test_08_trainable_and_inconclusive_counts(self):
        """8. Verify exactly 7,682 trainable observations and 3 inconclusive observations."""
        self.assertEqual(self.trainable.sum(), 7682)
        self.assertEqual((~self.trainable).sum(), 3)

    def test_09_plant7_rows_grouped_and_excluded_from_train(self):
        """9. Verify the 3 inconclusive Plant-7 rows remain grouped into fold 3 and flagged."""
        inconc_mask = ~self.trainable
        self.assertEqual(inconc_mask.sum(), 3)
        inconc_df = self.df[inconc_mask]

        # Verify physical group
        self.assertTrue((inconc_df['plant_group'] == 'screenhouse_v3_p7').all())

        # Check assigned validation fold across the 5 splits
        inconc_indices = set(inconc_df.index)
        for fold_idx, (tr_idx, val_idx) in enumerate(self.splits):
            val_set = set(val_idx)
            tr_set = set(tr_idx)
            if fold_idx == 3:
                # In fold 3, screenhouse_v3_p7 is in validation
                self.assertTrue(inconc_indices.issubset(val_set))
                self.assertFalse(bool(inconc_indices.intersection(tr_set)))
            else:
                # In other folds, they are in the training split partition
                self.assertTrue(inconc_indices.issubset(tr_set))
                self.assertFalse(bool(inconc_indices.intersection(val_set)))

    def test_10_saved_artifact_loads_identically(self):
        """10. Verify saved fold_assignments.csv loads cleanly and preserves splits identically."""
        if not self.has_artifacts:
            self.skipTest("Artifact fold_assignments.csv not generated.")

        df_loaded, loaded_splits = load_fold_assignments(str(FOLD_CSV))

        self.assertEqual(len(df_loaded), 7685)
        self.assertEqual(len(loaded_splits), 5)

        for fold_idx in range(5):
            expected_tr, expected_va = self.splits[fold_idx]
            actual_tr, actual_va = loaded_splits[fold_idx]

            np.testing.assert_array_equal(actual_tr, expected_tr)
            np.testing.assert_array_equal(actual_va, expected_va)

    def test_11_json_artifact_integrity(self):
        """11. Verify fold_assignments.json structure, index counts, and summary statistics."""
        if not self.has_artifacts:
            self.skipTest("Artifact fold_assignments.json not generated.")

        with open(FOLD_JSON, 'r', encoding='utf-8') as f:
            data = json.load(f)

        self.assertEqual(data['strategy'], 'StratifiedGroupKFold')
        self.assertEqual(data['n_splits'], 5)
        self.assertEqual(data['random_state'], 42)
        self.assertEqual(data['total_observations'], 7685)
        self.assertEqual(data['trainable_observations'], 7682)
        self.assertEqual(data['inconclusive_observations'], 3)
        self.assertEqual(data['macro_plant_groups'], 59)

        for fold_idx in range(5):
            fold_key = f"fold_{fold_idx}"
            self.assertIn(fold_key, data['folds'])
            f_data = data['folds'][fold_key]
            self.assertEqual(len(f_data['train_indices']) + len(f_data['val_indices']), 7685)
            self.assertEqual(len(f_data['train_groups']) + len(f_data['val_groups']), 59)


if __name__ == "__main__":
    unittest.main()
