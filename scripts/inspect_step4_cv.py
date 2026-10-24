"""
scripts/inspect_step4_cv.py

Diagnostic and simulation script for Step 4:
5-Fold Plant-Grouped Cross-Validation.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

PROCESSED_DIR = Path("data/processed")
COHORT_CSV = PROCESSED_DIR / "cohort_metadata.csv"

def inspect_cv():
    df = pd.read_csv(COHORT_CSV)
    print(f"Loaded cohort metadata: {len(df)} rows")
    assert len(df) == 7685, f"Expected 7,685 rows, got {len(df)}"

    y = df['class'].values
    groups = df['plant_group'].values
    trainable = df['is_trainable'].values

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    splits = list(sgkf.split(df, y, groups=groups))

    val_appearance_count = np.zeros(len(df), dtype=int)
    assigned_fold = np.full(len(df), -1, dtype=int)

    all_groups = set(groups)
    print(f"Total unique macro plant groups: {len(all_groups)}")
    assert len(all_groups) == 59

    fold_records = []

    for fold_idx, (train_idx, val_idx) in enumerate(splits):
        val_appearance_count[val_idx] += 1
        assigned_fold[val_idx] = fold_idx

        tr_groups = set(groups[train_idx])
        va_groups = set(groups[val_idx])

        # Leakage checks
        group_overlap = tr_groups.intersection(va_groups)
        row_overlap = set(train_idx).intersection(set(val_idx))

        # Class counts
        y_tr = y[train_idx]
        y_va = y[val_idx]

        tr_cls_cnt = pd.Series(y_tr).value_counts().to_dict()
        va_cls_cnt = pd.Series(y_va).value_counts().to_dict()

        # Inconclusive Plant-7 counts
        inconc_tr = np.sum(~trainable[train_idx])
        inconc_va = np.sum(~trainable[val_idx])

        fold_records.append({
            'fold': fold_idx,
            'train_rows': len(train_idx),
            'val_rows': len(val_idx),
            'total_rows': len(train_idx) + len(val_idx),
            'train_groups': len(tr_groups),
            'val_groups': len(va_groups),
            'total_groups': len(tr_groups) + len(va_groups),
            'group_overlap': len(group_overlap),
            'row_overlap': len(row_overlap),
            'train_hlt': tr_cls_cnt.get(1, 0),
            'train_cbsd': tr_cls_cnt.get(2, 0),
            'train_cmd': tr_cls_cnt.get(3, 0),
            'val_hlt': va_cls_cnt.get(1, 0),
            'val_cbsd': va_cls_cnt.get(2, 0),
            'val_cmd': va_cls_cnt.get(3, 0),
            'val_hlt_pct': va_cls_cnt.get(1, 0) / len(val_idx) * 100,
            'val_cbsd_pct': va_cls_cnt.get(2, 0) / len(val_idx) * 100,
            'val_cmd_pct': va_cls_cnt.get(3, 0) / len(val_idx) * 100,
            'inconc_tr': inconc_tr,
            'inconc_va': inconc_va,
        })

    df_folds = pd.DataFrame(fold_records)
    print("\n--- FOLD SUMMARY ---")
    print(df_folds.to_string(index=False))

    print("\n--- COVERAGE CHECKS ---")
    all_once = np.all(val_appearance_count == 1)
    print(f"Every row validated exactly once: {all_once}")
    print(f"Min appearances: {val_appearance_count.min()}, Max appearances: {val_appearance_count.max()}")
    print(f"Unassigned rows: {np.sum(assigned_fold == -1)}")

    # Inconclusive Plant 7 details
    inconc_mask = ~trainable
    print("\n--- INCONCLUSIVE PLANT-7 CHECK ---")
    print(f"Total inconclusive rows: {np.sum(inconc_mask)}")
    inconc_df = df[inconc_mask]
    for idx, row in inconc_df.iterrows():
        print(f"  Row {idx}: ID={row['image_name']}, plant_group={row['plant_group']}, assigned_val_fold={assigned_fold[idx]}")

if __name__ == "__main__":
    inspect_cv()
