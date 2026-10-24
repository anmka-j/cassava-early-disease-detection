"""
scripts/execute_step5_pls_da.py

Step 5: Leakage-Safe Fold-wise PLS-DA (20 Components).
Uses frozen Step 4 fold assignments and Step 3 SNV artifacts.
Fits independent PLSRegression(n_components=20, scale=True) per fold on trainable rows only,
excluding the 3 inconclusive Plant-7 observations from every fitting operation.
Generates 20-D latent representations, diagnostic classification metrics, and saves artifacts.
"""

import os
import sys
import json
import time
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

PROCESSED_DIR = REPO_ROOT / "data" / "processed"
ROOT_PROCESSED_DIR = REPO_ROOT / "processed"
PLS_DA_DIR = PROCESSED_DIR / "pls_da"
ROOT_PLS_DA_DIR = ROOT_PROCESSED_DIR / "pls_da"
REPORTS_DIR = REPO_ROOT / "reports"
OUTPUTS_REPORTS_DIR = REPO_ROOT / "outputs" / "reports"

COHORT_CSV = PROCESSED_DIR / "cohort_metadata.csv"
FOLD_CSV = PROCESSED_DIR / "fold_assignments.csv"
FOLD_JSON = PROCESSED_DIR / "fold_assignments.json"
SNV_BG_NPY = PROCESSED_DIR / "snv_bg.npy"

from src.preprocessing.preprocess import get_early_stage_mask


def execute_step5_pls_da():
    print("=" * 80)
    print("STEP 5: LEAKAGE-SAFE FOLD-WISE PLS-DA (20 COMPONENTS)")
    print("=" * 80)

    start_time = time.time()

    # 1. Load frozen fold assignments and cohort data
    print("\n[1] Loading frozen Step 4 fold assignments and Step 3 SNV spectral data...")
    assert FOLD_CSV.exists(), f"Fold assignments CSV not found at {FOLD_CSV}"
    assert SNV_BG_NPY.exists(), f"SNV B+G matrix not found at {SNV_BG_NPY}"

    df_assign = pd.read_csv(FOLD_CSV)
    df_cohort = pd.read_csv(COHORT_CSV) if COHORT_CSV.exists() else df_assign

    n_obs = len(df_assign)
    assert n_obs == 7685, f"Expected 7,685 rows, got {n_obs}"

    X_bg = np.load(SNV_BG_NPY)
    assert X_bg.shape == (7685, 7296), f"Expected shape (7685, 7296), got {X_bg.shape}"
    assert not np.isnan(X_bg).any(), "NaN values detected in input spectral data!"
    assert not np.isinf(X_bg).any(), "Infinite values detected in input spectral data!"
    print(f"  Loaded concatenated SNV B+G matrix: {X_bg.shape} ({X_bg.dtype})")

    # Early stage mask for evaluation
    early_mask = get_early_stage_mask(df_cohort)
    print(f"  Early-stage evaluation subset size: {int(np.sum(early_mask))} / {n_obs} ({np.mean(early_mask)*100:.2f}%)")

    # 2. Plant-7 verification
    print("\n[2] Verifying the 3 inconclusive Plant-7 observations...")
    inconc_mask = ~df_assign['is_trainable'].values
    inconc_indices = np.where(inconc_mask)[0].tolist()
    print(f"  Inconclusive observation row indices: {inconc_indices}")
    for idx in inconc_indices:
        r = df_assign.iloc[idx]
        print(f"    Row {idx}: ID={r['image_name']}, group={r['plant_group']}, assigned_val_fold={r['fold']} (fold_1indexed={r['fold_1indexed']})")
        assert r['plant_group'] == 'screenhouse_v3_p7'
        assert r['fold'] == 3, f"Expected Plant 7 in validation fold 3 (1-indexed 4), got {r['fold']}"
        assert not r['is_trainable']

    # 3. Create output directory structure
    PLS_DA_DIR.mkdir(parents=True, exist_ok=True)
    ROOT_PLS_DA_DIR.mkdir(parents=True, exist_ok=True)

    # 4. Fit fold-wise PLS-DA models
    print("\n[3] Fitting independent PLS-DA (20 components, scale=True) per fold...")
    classes = np.array([1, 2, 3])  # 1 = HLT, 2 = CBSD, 3 = CMD
    fold_summaries = []

    for fold_idx in range(5):
        fold_num = fold_idx + 1
        print(f"\n--- Processing Fold {fold_num} / 5 (0-indexed: fold {fold_idx}) ---")

        # Partition indices strictly from frozen assignments
        val_mask = (df_assign['fold'] == fold_idx).values
        train_mask_all = (df_assign['fold'] != fold_idx).values

        # MOST IMPORTANT REQUIREMENT: Exclude inconclusive observations from PLS fitting
        train_fit_mask = train_mask_all & df_assign['is_trainable'].values

        val_indices = np.where(val_mask)[0]
        train_indices_all = np.where(train_mask_all)[0]
        train_fit_indices = np.where(train_fit_mask)[0]

        n_val = len(val_indices)
        n_train_all = len(train_indices_all)
        n_train_fit = len(train_fit_indices)
        n_excluded = n_train_all - n_train_fit

        print(f"  Total train partition rows: {n_train_all}")
        print(f"  Trainable PLS fitting rows: {n_train_fit}")
        print(f"  Excluded inconclusive rows from fitting: {n_excluded}")
        print(f"  Validation rows: {n_val}")

        # Strict checks on exclusion
        if fold_idx == 3:
            # Plant-7 is in validation, so 0 inconclusive in train partition
            assert n_excluded == 0, f"Expected 0 excluded in fold 3, got {n_excluded}"
            assert n_train_fit == 6125, f"Expected 6,125 trainable rows in fold 3, got {n_train_fit}"
        else:
            # Plant-7 is in training partition, exactly 3 rows must be excluded
            assert n_excluded == 3, f"Expected 3 excluded in fold {fold_idx}, got {n_excluded}"
            assert set(inconc_indices).issubset(set(train_indices_all))
            assert not bool(set(inconc_indices).intersection(set(train_fit_indices)))

        # Leakage check: Fitting rows must have 0 overlap with validation rows
        assert len(set(train_fit_indices).intersection(set(val_indices))) == 0, "LEAKAGE: fitting rows overlap with val rows!"
        assert len(set(train_indices_all).intersection(set(val_indices))) == 0, "LEAKAGE: train rows overlap with val rows!"

        # Extract matrices
        X_tr_fit = X_bg[train_fit_indices]
        y_tr_fit = df_assign.loc[train_fit_indices, 'class'].values
        X_va = X_bg[val_indices]
        y_va = df_assign.loc[val_indices, 'class'].values

        # One-hot indicator matrix for multi-class PLS-DA
        Y_tr_onehot = np.zeros((len(y_tr_fit), len(classes)), dtype=np.float32)
        for c_idx, c_val in enumerate(classes):
            Y_tr_onehot[y_tr_fit == c_val, c_idx] = 1.0

        # Fit independent PLSRegression model
        t_fit_start = time.time()
        pls = PLSRegression(n_components=20, scale=True, max_iter=500)
        pls.fit(X_tr_fit, Y_tr_onehot)
        t_fit = time.time() - t_fit_start
        print(f"  PLS model fitted in {t_fit:.2f}s (n_components=20, scale=True)")

        # Generate 20-dimensional latent representations
        X_tr_pls = pls.transform(X_tr_fit)
        X_va_pls = pls.transform(X_va)

        assert X_tr_pls.shape == (n_train_fit, 20), f"Expected train shape ({n_train_fit}, 20), got {X_tr_pls.shape}"
        assert X_va_pls.shape == (n_val, 20), f"Expected val shape ({n_val}, 20), got {X_va_pls.shape}"
        assert not np.isnan(X_tr_pls).any() and not np.isinf(X_tr_pls).any()
        assert not np.isnan(X_va_pls).any() and not np.isinf(X_va_pls).any()

        # Classification diagnostic prediction using canonical PLS-DA indicator argmax
        Y_va_pred_cont = pls.predict(X_va)
        pred_class_indices = np.argmax(Y_va_pred_cont, axis=1)
        y_va_pred = classes[pred_class_indices]

        # Calculate metrics
        acc = float(accuracy_score(y_va, y_va_pred))
        macro_f1 = float(f1_score(y_va, y_va_pred, average='macro'))

        # Early-stage diagnostic subset
        early_sub_mask = early_mask[val_indices]
        if np.any(early_sub_mask):
            early_f1 = float(f1_score(y_va[early_sub_mask], y_va_pred[early_sub_mask], average='macro'))
            early_acc = float(accuracy_score(y_va[early_sub_mask], y_va_pred[early_sub_mask]))
        else:
            early_f1 = float('nan')
            early_acc = float('nan')

        # Trainable validation subset (excluding inconclusive Plant-7 in Fold 4)
        val_trainable_mask = df_assign.loc[val_indices, 'is_trainable'].values
        acc_trainable = float(accuracy_score(y_va[val_trainable_mask], y_va_pred[val_trainable_mask]))
        macro_f1_trainable = float(f1_score(y_va[val_trainable_mask], y_va_pred[val_trainable_mask], average='macro'))

        print(f"  Validation Accuracy: {acc:.4f} ({acc*100:.2f}%)")
        print(f"  Validation Macro F1: {macro_f1:.4f}")
        print(f"  Early-Stage Macro F1: {early_f1:.4f}")

        # Save fold artifacts
        fold_dir_data = PLS_DA_DIR / f"fold_{fold_num}"
        fold_dir_root = ROOT_PLS_DA_DIR / f"fold_{fold_num}"
        fold_dir_data.mkdir(parents=True, exist_ok=True)
        fold_dir_root.mkdir(parents=True, exist_ok=True)

        # Save model
        with open(fold_dir_data / "pls_model.pkl", "wb") as f:
            pickle.dump(pls, f)
        with open(fold_dir_root / "pls_model.pkl", "wb") as f:
            pickle.dump(pls, f)

        # Save arrays (float32 for efficiency)
        np.save(fold_dir_data / "train_pls.npy", X_tr_pls.astype(np.float32))
        np.save(fold_dir_data / "val_pls.npy", X_va_pls.astype(np.float32))
        np.save(fold_dir_data / "train_indices.npy", train_fit_indices)
        np.save(fold_dir_data / "val_indices.npy", val_indices)
        np.save(fold_dir_data / "predictions.npy", y_va_pred)

        np.save(fold_dir_root / "train_pls.npy", X_tr_pls.astype(np.float32))
        np.save(fold_dir_root / "val_pls.npy", X_va_pls.astype(np.float32))
        np.save(fold_dir_root / "train_indices.npy", train_fit_indices)
        np.save(fold_dir_root / "val_indices.npy", val_indices)
        np.save(fold_dir_root / "predictions.npy", y_va_pred)

        # Save fold metrics json
        fold_metrics = {
            'fold': fold_idx,
            'fold_1indexed': fold_num,
            'n_components': 20,
            'scale': True,
            'train_total_rows': n_train_all,
            'train_fit_rows': n_train_fit,
            'excluded_inconclusive_rows': n_excluded,
            'val_rows': n_val,
            'val_trainable_rows': int(np.sum(val_trainable_mask)),
            'early_stage_val_rows': int(np.sum(early_sub_mask)),
            'accuracy': acc,
            'macro_f1': macro_f1,
            'accuracy_trainable_val': acc_trainable,
            'macro_f1_trainable_val': macro_f1_trainable,
            'early_stage_macro_f1': early_f1,
            'early_stage_accuracy': early_acc,
            'fit_time_seconds': round(t_fit, 2)
        }
        with open(fold_dir_data / "metrics.json", "w", encoding='utf-8') as f:
            json.dump(fold_metrics, f, indent=2)
        with open(fold_dir_root / "metrics.json", "w", encoding='utf-8') as f:
            json.dump(fold_metrics, f, indent=2)

        fold_summaries.append(fold_metrics)

    # 5. Combined Summary Table
    df_summary = pd.DataFrame(fold_summaries)

    accs = df_summary['accuracy'].values
    f1s = df_summary['macro_f1'].values
    early_f1s = df_summary['early_stage_macro_f1'].values

    mean_acc, std_acc = float(np.mean(accs)), float(np.std(accs, ddof=1))
    mean_f1, std_f1 = float(np.mean(f1s)), float(np.std(f1s, ddof=1))
    mean_early_f1, std_early_f1 = float(np.mean(early_f1s)), float(np.std(early_f1s, ddof=1))

    print("\n" + "=" * 80)
    print("STEP 5 PLS-DA CROSS-VALIDATION SUMMARY")
    print("=" * 80)
    print(f"{'Fold':<6} | {'Train Fit':<10} | {'Val Rows':<9} | {'Accuracy':<10} | {'Macro F1':<10} | {'Early F1':<10}")
    print("-" * 65)
    for row in fold_summaries:
        print(f"{row['fold_1indexed']:<6} | {row['train_fit_rows']:<10} | {row['val_rows']:<9} | {row['accuracy']:<10.4f} | {row['macro_f1']:<10.4f} | {row['early_stage_macro_f1']:<10.4f}")
    print("-" * 65)
    print(f"{'Mean':<6} | {'-':<10} | {'-':<9} | {mean_acc:<10.4f} | {mean_f1:<10.4f} | {mean_early_f1:<10.4f}")
    print(f"{'SD':<6}   | {'-':<10} | {'-':<9} | {std_acc:<10.4f} | {std_f1:<10.4f} | {std_early_f1:<10.4f}")
    print("=" * 80)

    # Save summary CSV & JSON
    summary_csv_cols = [
        'fold_1indexed', 'train_total_rows', 'train_fit_rows', 'val_rows',
        'n_components', 'accuracy', 'macro_f1', 'early_stage_macro_f1',
        'accuracy_trainable_val', 'macro_f1_trainable_val', 'excluded_inconclusive_rows'
    ]
    df_summary[summary_csv_cols].to_csv(PLS_DA_DIR / "pls_da_fold_summary.csv", index=False)
    df_summary[summary_csv_cols].to_csv(ROOT_PLS_DA_DIR / "pls_da_fold_summary.csv", index=False)

    overall_json = {
        'model': 'PLSRegression',
        'n_components': 20,
        'scale': True,
        'folds': fold_summaries,
        'mean_metrics': {
            'accuracy_mean': round(mean_acc, 6),
            'accuracy_std': round(std_acc, 6),
            'macro_f1_mean': round(mean_f1, 6),
            'macro_f1_std': round(std_f1, 6),
            'early_stage_macro_f1_mean': round(mean_early_f1, 6),
            'early_stage_macro_f1_std': round(std_early_f1, 6)
        }
    }
    with open(PLS_DA_DIR / "pls_da_summary.json", "w", encoding='utf-8') as f:
        json.dump(overall_json, f, indent=2)
    with open(ROOT_PLS_DA_DIR / "pls_da_summary.json", "w", encoding='utf-8') as f:
        json.dump(overall_json, f, indent=2)

    elapsed = time.time() - start_time
    print(f"\nStep 5 PLS-DA execution successfully completed in {elapsed:.2f} seconds.")
    return fold_summaries, overall_json


if __name__ == "__main__":
    execute_step5_pls_da()
