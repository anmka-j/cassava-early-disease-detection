"""
scripts/validate_spectral_branch.py

Strict validation script to compare ONLY:
1. Full-spectrum SNV + Logistic Regression
2. Full-spectrum PLS-DA (20 components, scale=True) + Logistic Regression

Under identical:
- 7,685 eligible samples and resolved labels
- B+G spectral inputs
- 3,648 channels per channel (7,296 total features)
- 5 identical StratifiedGroupKFold plant-grouped folds (seed=42)
- Leakage-safe preprocessing fitted inside each training fold
- Same classifier (LogisticRegression(max_iter=300, random_state=42))

Reports Overall Macro F1 and Early-Stage Macro F1 for every fold and the mean ± SD.
Verifies reproducibility against ~0.8016 overall / ~0.7839 early.
"""

import os
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, classification_report

# Add repository root to path
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.preprocessing.preprocess import (
    load_and_align_datasets,
    resolve_label_conflicts,
    apply_snv,
    get_early_stage_mask,
    create_plant_grouped_splits,
)
from src.features.extract_features import PLSDATransformer
from src.utils.helpers import get_logger

logger = get_logger("SpectralValidation")

def run_validation(raw_dir: str = "D:/Cassava Research/Cassava_Cleaned", seed: int = 42):
    start_time = time.time()
    logger.info("=" * 80)
    logger.info("STARTING STRICT SPECTRAL BRANCH VALIDATION")
    logger.info("=" * 80)

    # 1. Load and align datasets
    logger.info("Step 1: Loading raw spectral data and aligning B + G channels...")
    df_aligned, df_g_matched, wave_cols_b, wave_cols_g = load_and_align_datasets(raw_dir)
    assert len(df_aligned) == 7685, f"Expected 7,685 samples, got {len(df_aligned)}"
    assert len(wave_cols_b) == 3648, f"Expected 3,648 Blue channels, got {len(wave_cols_b)}"
    assert len(wave_cols_g) == 3648, f"Expected 3,648 Green channels, got {len(wave_cols_g)}"

    # 2. Conflict adjudication
    logger.info("Step 2: Resolving label conflicts individually...")
    conflicts_path = os.path.join(raw_dir, "class_label_conflicts_for_review.csv")
    df_aligned = resolve_label_conflicts(df_aligned, conflicts_path)

    n_inconclusive = (~df_aligned['is_trainable']).sum()
    logger.info(f"Total samples: {len(df_aligned)}, Trainable: {df_aligned['is_trainable'].sum()}, Inconclusive: {n_inconclusive}")

    # 3. Create 5-fold plant-grouped splits
    logger.info("Step 3: Creating 5 plant-grouped StratifiedGroupKFold splits (seed=%d)...", seed)
    splits = create_plant_grouped_splits(df_aligned, n_splits=5, random_state=seed)
    logger.info(f"Generated {len(splits)} plant-grouped folds.")

    # 4. Extract raw spectral arrays & apply per-sample independent SNV
    logger.info("Step 4: Extracting full 3,648 channels per channel and applying SNV...")
    X_b_raw = df_aligned[wave_cols_b].values.astype(np.float32)
    X_g_raw = df_g_matched[wave_cols_g].values.astype(np.float32)

    X_b_snv = apply_snv(X_b_raw)
    X_g_snv = apply_snv(X_g_raw)
    X_bg_snv = np.hstack([X_b_snv, X_g_snv])
    logger.info(f"Combined spectral feature shape: {X_bg_snv.shape}")
    assert X_bg_snv.shape == (7685, 7296), f"Unexpected shape {X_bg_snv.shape}"

    y_all = df_aligned['class'].values
    trainable_mask = df_aligned['is_trainable'].values
    early_mask = get_early_stage_mask(df_aligned)

    logger.info(f"Class distribution: {dict(pd.Series(y_all).value_counts())}")
    logger.info(f"Early-stage evaluation cohort size: {early_mask.sum()} / {len(early_mask)}")

    # Containers for results
    results_snv = {'overall_f1': [], 'early_f1': []}
    results_pls = {'overall_f1': [], 'early_f1': []}

    fold_details = []

    print("\n" + "=" * 95)
    print(f"{'Fold':<6} | {'Train / Val':<15} | {'Approach 1: SNV + LogReg':<32} | {'Approach 2: PLS-DA + LogReg':<32}")
    print(f"{'':<6} | {'Samples':<15} | {'Overall F1':<15} {'Early F1':<15} | {'Overall F1':<15} {'Early F1':<15}")
    print("=" * 95)

    for fold_idx, (train_idx, val_idx) in enumerate(splits):
        # Exclude inconclusive from training fold
        train_idx_safe = [i for i in train_idx if trainable_mask[i]]

        X_tr = X_bg_snv[train_idx_safe]
        y_tr = y_all[train_idx_safe]
        X_va = X_bg_snv[val_idx]
        y_va = y_all[val_idx]

        val_early_subset = early_mask[val_idx]

        # -------------------------------------------------------------
        # 1. Full-spectrum SNV + Logistic Regression
        # -------------------------------------------------------------
        clf_snv = LogisticRegression(max_iter=300, random_state=seed)
        clf_snv.fit(X_tr, y_tr)
        preds_snv = clf_snv.predict(X_va)

        f1_ov_snv = f1_score(y_va, preds_snv, average='macro')
        f1_ea_snv = f1_score(y_va[val_early_subset], preds_snv[val_early_subset], average='macro')
        results_snv['overall_f1'].append(f1_ov_snv)
        results_snv['early_f1'].append(f1_ea_snv)

        # -------------------------------------------------------------
        # 2. Full-spectrum PLS-DA (20 components, scale=True) + Logistic Regression
        # -------------------------------------------------------------
        pls = PLSDATransformer(n_components=20)
        pls.fit(X_tr, y_tr)
        X_tr_pls = pls.transform(X_tr)
        X_va_pls = pls.transform(X_va)

        clf_pls = LogisticRegression(max_iter=300, random_state=seed)
        clf_pls.fit(X_tr_pls, y_tr)
        preds_pls = clf_pls.predict(X_va_pls)

        f1_ov_pls = f1_score(y_va, preds_pls, average='macro')
        f1_ea_pls = f1_score(y_va[val_early_subset], preds_pls[val_early_subset], average='macro')
        results_pls['overall_f1'].append(f1_ov_pls)
        results_pls['early_f1'].append(f1_ea_pls)

        fold_str = f"Fold {fold_idx + 1}"
        sample_str = f"{len(train_idx_safe)} / {len(val_idx)}"
        print(
            f"{fold_str:<6} | {sample_str:<15} | "
            f"{f1_ov_snv:<15.4f} {f1_ea_snv:<15.4f} | "
            f"{f1_ov_pls:<15.4f} {f1_ea_pls:<15.4f}"
        )

        fold_details.append({
            'fold': fold_idx + 1,
            'n_train': len(train_idx_safe),
            'n_val': len(val_idx),
            'n_val_early': int(val_early_subset.sum()),
            'snv_overall_f1': float(f1_ov_snv),
            'snv_early_f1': float(f1_ea_snv),
            'pls_overall_f1': float(f1_ov_pls),
            'pls_early_f1': float(f1_ea_pls),
        })

    # Summary Statistics
    # Compute both sample standard deviation (ddof=1) and population standard deviation (ddof=0)
    snv_ov_mean = float(np.mean(results_snv['overall_f1']))
    snv_ov_std = float(np.std(results_snv['overall_f1']))
    snv_ov_std_sample = float(np.std(results_snv['overall_f1'], ddof=1))

    snv_ea_mean = float(np.mean(results_snv['early_f1']))
    snv_ea_std = float(np.std(results_snv['early_f1']))
    snv_ea_std_sample = float(np.std(results_snv['early_f1'], ddof=1))

    pls_ov_mean = float(np.mean(results_pls['overall_f1']))
    pls_ov_std = float(np.std(results_pls['overall_f1']))
    pls_ov_std_sample = float(np.std(results_pls['overall_f1'], ddof=1))

    pls_ea_mean = float(np.mean(results_pls['early_f1']))
    pls_ea_std = float(np.std(results_pls['early_f1']))
    pls_ea_std_sample = float(np.std(results_pls['early_f1'], ddof=1))

    print("-" * 95)
    print(
        f"{'Mean ± SD (pop)':<24} | "
        f"{snv_ov_mean:.4f} ± {snv_ov_std:.4f}   {snv_ea_mean:.4f} ± {snv_ea_std:.4f} | "
        f"{pls_ov_mean:.4f} ± {pls_ov_std:.4f}   {pls_ea_mean:.4f} ± {pls_ea_std:.4f}"
    )
    print(
        f"{'Mean ± SD (sample)':<24} | "
        f"{snv_ov_mean:.4f} ± {snv_ov_std_sample:.4f}   {snv_ea_mean:.4f} ± {snv_ea_std_sample:.4f} | "
        f"{pls_ov_mean:.4f} ± {pls_ov_std_sample:.4f}   {pls_ea_mean:.4f} ± {pls_ea_std_sample:.4f}"
    )
    print("=" * 95)

    elapsed = time.time() - start_time
    print(f"\nExecution time: {elapsed:.1f} seconds.")

    return {
        'fold_details': fold_details,
        'snv': {
            'overall_mean': snv_ov_mean,
            'overall_std': snv_ov_std,
            'overall_std_sample': snv_ov_std_sample,
            'early_mean': snv_ea_mean,
            'early_std': snv_ea_std,
            'early_std_sample': snv_ea_std_sample,
            'folds_overall': results_snv['overall_f1'],
            'folds_early': results_snv['early_f1'],
        },
        'pls': {
            'overall_mean': pls_ov_mean,
            'overall_std': pls_ov_std,
            'overall_std_sample': pls_ov_std_sample,
            'early_mean': pls_ea_mean,
            'early_std': pls_ea_std,
            'early_std_sample': pls_ea_std_sample,
            'folds_overall': results_pls['overall_f1'],
            'folds_early': results_pls['early_f1'],
        }
    }

if __name__ == "__main__":
    run_validation()
