"""
scripts/execute_step4_cv.py

Step 4: Leakage-Safe 5-Fold Plant-Grouped Cross-Validation.
Uses the validated Step 3 cohort metadata (7,685 observations, 59 macro plant groups).
Creates, validates, and saves deterministic fold assignments.
"""

import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

REPO_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
ROOT_PROCESSED_DIR = REPO_ROOT / "processed"
REPORTS_DIR = REPO_ROOT / "reports"
OUTPUTS_REPORTS_DIR = REPO_ROOT / "outputs" / "reports"

COHORT_CSV = PROCESSED_DIR / "cohort_metadata.csv"


def execute_step4_cv():
    print("=" * 80)
    print("STEP 4: LEAKAGE-SAFE 5-FOLD PLANT-GROUPED CROSS-VALIDATION")
    print("=" * 80)

    start_time = time.time()

    # 1. Load validated Step 3 cohort metadata
    print("\n[1] Loading validated cohort metadata from Step 3...")
    assert COHORT_CSV.exists(), f"Cohort metadata not found at {COHORT_CSV}"
    df = pd.read_csv(COHORT_CSV)

    n_obs = len(df)
    n_groups = df['plant_group'].nunique()
    n_trainable = int(df['is_trainable'].sum())
    n_inconclusive = int((~df['is_trainable']).sum())

    print(f"  Total observations: {n_obs}")
    print(f"  Unique macro plant groups: {n_groups}")
    print(f"  Trainable observations: {n_trainable}")
    print(f"  Inconclusive observations: {n_inconclusive}")

    assert n_obs == 7685, f"Expected 7,685 observations, got {n_obs}"
    assert n_groups == 59, f"Expected 59 macro plant groups, got {n_groups}"
    assert n_trainable == 7682, f"Expected 7,682 trainable observations, got {n_trainable}"
    assert n_inconclusive == 3, f"Expected 3 inconclusive observations, got {n_inconclusive}"

    # 2. Execute StratifiedGroupKFold
    print("\n[2] Executing StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)...")
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    y = df['class'].values
    groups = df['plant_group'].values
    trainable = df['is_trainable'].values

    splits = list(sgkf.split(df, y, groups=groups))
    assert len(splits) == 5, f"Expected 5 splits, got {len(splits)}"

    # 3. Validation and Leakage Checks
    print("\n[3] Validating fold separation, coverage, and leakage invariants...")
    val_occurrences = np.zeros(n_obs, dtype=int)
    assigned_fold = np.full(n_obs, -1, dtype=int)

    fold_stats = []
    json_folds_data = {}

    for fold_idx, (train_idx, val_idx) in enumerate(splits):
        val_occurrences[val_idx] += 1
        assigned_fold[val_idx] = fold_idx

        tr_groups = set(groups[train_idx])
        va_groups = set(groups[val_idx])

        # Strict group leakage check
        group_overlap = tr_groups.intersection(va_groups)
        assert len(group_overlap) == 0, f"Fold {fold_idx} has group leakage: {group_overlap}"

        # Strict row leakage check
        row_overlap = set(train_idx).intersection(set(val_idx))
        assert len(row_overlap) == 0, f"Fold {fold_idx} has row leakage: {row_overlap}"

        # Row counts
        assert len(train_idx) + len(val_idx) == 7685, f"Fold {fold_idx} row sum != 7685"
        assert len(tr_groups) + len(va_groups) == 59, f"Fold {fold_idx} group sum != 59"

        # Class counts
        y_tr = y[train_idx]
        y_va = y[val_idx]

        tr_cls_cnt = pd.Series(y_tr).value_counts().to_dict()
        va_cls_cnt = pd.Series(y_va).value_counts().to_dict()

        # Inconclusive Plant-7 count in validation
        inconc_va = int(np.sum(~trainable[val_idx]))
        inconc_tr = int(np.sum(~trainable[train_idx]))

        fold_stat = {
            'fold': fold_idx,
            'fold_1indexed': fold_idx + 1,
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
            'val_hlt_pct': round(va_cls_cnt.get(1, 0) / len(val_idx) * 100, 2),
            'val_cbsd_pct': round(va_cls_cnt.get(2, 0) / len(val_idx) * 100, 2),
            'val_cmd_pct': round(va_cls_cnt.get(3, 0) / len(val_idx) * 100, 2),
            'inconclusive_train': inconc_tr,
            'inconclusive_val': inconc_va,
        }
        fold_stats.append(fold_stat)

        # JSON data structure
        json_folds_data[f"fold_{fold_idx}"] = {
            'fold_index': fold_idx,
            'train_indices': train_idx.tolist(),
            'val_indices': val_idx.tolist(),
            'train_trainable_indices': [i for i in train_idx.tolist() if trainable[i]],
            'train_groups': sorted(list(tr_groups)),
            'val_groups': sorted(list(va_groups)),
            'statistics': fold_stat
        }

    # Coverage verification
    assert np.all(val_occurrences == 1), "Not every observation appears exactly once in validation!"
    assert np.sum(assigned_fold == -1) == 0, "Some observations were unassigned to a fold!"
    print("  Zero group overlap verified across all 5 folds.")
    print("  Zero row overlap verified across all 5 folds.")
    print("  Every single one of the 7,685 rows appears in validation exactly once.")

    # 4. Check Inconclusive Plant-7
    print("\n[4] Verifying Inconclusive Plant-7 observations...")
    inconc_indices = np.where(~trainable)[0].tolist()
    print(f"  Inconclusive row indices: {inconc_indices}")
    for idx in inconc_indices:
        row = df.iloc[idx]
        f_assigned = assigned_fold[idx]
        print(f"    Index {idx}: ID={row['image_name']}, group={row['plant_group']}, assigned_val_fold={f_assigned}")
        assert row['plant_group'] == 'screenhouse_v3_p7', "Inconclusive row group mismatch!"
        assert f_assigned == 3, f"Expected fold 3, got fold {f_assigned}"
    print("  All 3 inconclusive Plant-7 rows remain grouped into fold 3 (val) and excluded from training loss in other folds.")

    # 5. Build and Save Reusable Artifacts
    print("\n[5] Building and saving reusable fold artifacts...")
    df_assignments = pd.DataFrame({
        'row_index': np.arange(n_obs),
        'fold': assigned_fold,
        'fold_1indexed': assigned_fold + 1,
        'join_key': df['join_key'],
        'image_name': df['image_name'],
        'source_experiment': df['source_experiment'],
        'variety': df['variety'],
        'plant': df['plant'],
        'plant_group': df['plant_group'],
        'class': df['class'],
        'is_trainable': df['is_trainable'],
        'conflict_status': df['conflict_status']
    })

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    ROOT_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    csv_path_data = PROCESSED_DIR / "fold_assignments.csv"
    json_path_data = PROCESSED_DIR / "fold_assignments.json"
    csv_path_root = ROOT_PROCESSED_DIR / "fold_assignments.csv"
    json_path_root = ROOT_PROCESSED_DIR / "fold_assignments.json"

    df_assignments.to_csv(csv_path_data, index=False)
    df_assignments.to_csv(csv_path_root, index=False)

    full_json_payload = {
        'strategy': 'StratifiedGroupKFold',
        'n_splits': 5,
        'shuffle': True,
        'random_state': 42,
        'total_observations': n_obs,
        'trainable_observations': n_trainable,
        'inconclusive_observations': n_inconclusive,
        'macro_plant_groups': n_groups,
        'fold_summary': fold_stats,
        'folds': json_folds_data
    }

    with open(json_path_data, 'w', encoding='utf-8') as f:
        json.dump(full_json_payload, f, indent=2)

    with open(json_path_root, 'w', encoding='utf-8') as f:
        json.dump(full_json_payload, f, indent=2)

    print(f"  Saved fold assignments CSV: {csv_path_data}")
    print(f"  Saved fold assignments JSON: {json_path_data}")
    print(f"  Mirror copies saved to: {csv_path_root} and {json_path_root}")

    # Display Summary Table
    df_summary = pd.DataFrame(fold_stats)
    print("\n" + "=" * 80)
    print("FOLD STATISTICS SUMMARY")
    print("=" * 80)
    print(df_summary[[
        'fold_1indexed', 'train_rows', 'val_rows', 'train_groups', 'val_groups',
        'group_overlap', 'row_overlap', 'val_hlt', 'val_cbsd', 'val_cmd',
        'val_hlt_pct', 'val_cbsd_pct', 'val_cmd_pct', 'inconclusive_val'
    ]].to_string(index=False))

    elapsed = time.time() - start_time
    print(f"\nStep 4 CV execution completed in {elapsed:.2f} seconds.")

    return df_assignments, fold_stats

if __name__ == "__main__":
    execute_step4_cv()
