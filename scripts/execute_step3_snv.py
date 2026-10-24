"""
scripts/execute_step3_snv.py

Step 3: Standard Normal Variate (SNV) Preprocessing and Verification.
Strictly executes SNV on Blue and Green spectral channels independently,
validates numerical invariants, checks data integrity, and saves outputs.
"""

import os
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

RAW_DIR = Path("D:/Cassava Research/Cassava_Cleaned")
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
ROOT_PROCESSED_DIR = REPO_ROOT / "processed"
REPORTS_DIR = REPO_ROOT / "reports"

from src.preprocessing.preprocess import (
    load_and_align_datasets,
    resolve_label_conflicts,
    META_COLS
)

def snv(X: np.ndarray, ddof: int = 0) -> np.ndarray:
    """Apply Standard Normal Variate (SNV) independently per observation (row-wise).
    
    Formula for observation i, channel j:
        x'_{i, j} = (x_{i, j} - mu_i) / sigma_i
    where:
        mu_i = mean of all spectral values for observation i
        sigma_i = standard deviation of all spectral values for observation i

    Args:
        X: 2D numpy array of shape (n_samples, n_channels).
        ddof: Degrees of freedom for standard deviation (default 0).

    Returns:
        X_snv: 2D numpy array of shape (n_samples, n_channels).

    Raises:
        ValueError: If any observation has zero standard deviation (sigma_i == 0).
    """
    if X.ndim != 2:
        raise ValueError(f"Expected 2D array, got shape {X.shape}")

    # Compute row-wise mean and standard deviation
    mu = np.mean(X, axis=1, keepdims=True)
    sigma = np.std(X, axis=1, keepdims=True, ddof=ddof)

    # Check for zero or non-finite standard deviation
    zero_var_mask = (sigma == 0) | np.isnan(sigma) | np.isinf(sigma)
    if np.any(zero_var_mask):
        zero_indices = np.where(zero_var_mask.flatten())[0].tolist()
        raise ValueError(
            f"Zero variance detected in {len(zero_indices)} observation(s): indices {zero_indices}."
        )

    return (X - mu) / sigma


def main():
    print("=" * 80)
    print("STEP 3: SNV PREPROCESSING & VERIFICATION")
    print("=" * 80)

    start_time = time.time()

    # 1. Load and align datasets
    print("\n[1] Loading raw spectral datasets and aligning paired cohort...")
    df_aligned, df_g_matched, wave_b, wave_g = load_and_align_datasets(str(RAW_DIR))
    
    # 2. Preserve Step 2 metadata normalizations
    print("[2] Preserving Step 2 metadata corrections...")
    # Field Week 10 variety normalization
    df_aligned.loc[df_aligned['join_key'].str.startswith('A10'), 'variety'] = 1
    df_aligned.loc[df_aligned['join_key'].str.startswith('B10'), 'variety'] = 2
    # Screenhouse Week 15 Plant 10 normalization
    df_aligned['plant'] = df_aligned['plant'].astype(str).replace({'1O': '10'})
    # Conflict adjudication (preserves 3 inconclusive Plant 7 as is_trainable=False)
    conflicts_path = RAW_DIR / "class_label_conflicts_for_review.csv"
    df_cohort = resolve_label_conflicts(df_aligned, str(conflicts_path))
    # Reconstruct plant_group
    df_cohort['plant_group'] = (
        df_cohort['source_experiment'].astype(str) + '_v' +
        df_cohort['variety'].astype(str) + '_p' +
        df_cohort['plant'].astype(str)
    )

    # Validate cohort dimensions
    n_obs = len(df_cohort)
    n_chan_b = len(wave_b)
    n_chan_g = len(wave_g)
    print(f"  Paired cohort observations: {n_obs}")
    print(f"  Blue spectral channels: {n_chan_b}")
    print(f"  Green spectral channels: {n_chan_g}")
    print(f"  Trainable observations: {df_cohort['is_trainable'].sum()}")
    print(f"  Inconclusive observations: {(~df_cohort['is_trainable']).sum()}")
    print(f"  Unique macro plant groups: {df_cohort['plant_group'].nunique()}")
    print(f"  Images verified on disk: {df_cohort['image_exists'].sum()} / {n_obs}")

    assert n_obs == 7685, f"Expected 7,685 rows, got {n_obs}"
    assert n_chan_b == 3648, f"Expected 3,648 Blue channels, got {n_chan_b}"
    assert n_chan_g == 3648, f"Expected 3,648 Green channels, got {n_chan_g}"
    assert df_cohort['plant_group'].nunique() == 59, f"Expected 59 plant groups, got {df_cohort['plant_group'].nunique()}"
    assert df_cohort['is_trainable'].sum() == 7682, f"Expected 7,682 trainable rows, got {df_cohort['is_trainable'].sum()}"

    # 3. Extract raw spectral matrices without imputation or trimming
    print("\n[3] Extracting raw spectral matrices (retaining observed zeros without imputation)...")
    # Using float64 for computation to prevent precision loss, can save as float32/float64
    X_b_raw = df_cohort[wave_b].values.astype(np.float64)
    X_g_raw = df_g_matched[wave_g].values.astype(np.float64)

    # Zero count audits
    b_zeros = int(np.sum(X_b_raw == 0))
    g_zeros = int(np.sum(X_g_raw == 0))
    b_total = X_b_raw.size
    g_total = X_g_raw.size
    print(f"  Blue raw zeros: {b_zeros:,} / {b_total:,} ({b_zeros / b_total * 100:.3f}%)")
    print(f"  Green raw zeros: {g_zeros:,} / {g_total:,} ({g_zeros / g_total * 100:.3f}%)")

    # Check row-wise standard deviations of raw spectra
    std_b_raw = np.std(X_b_raw, axis=1)
    std_g_raw = np.std(X_g_raw, axis=1)
    print(f"  Blue raw std: min = {np.min(std_b_raw):.6f}, max = {np.max(std_b_raw):.6f}")
    print(f"  Green raw std: min = {np.min(std_g_raw):.6f}, max = {np.max(std_g_raw):.6f}")

    if np.any(std_b_raw == 0):
        bad_b = np.where(std_b_raw == 0)[0]
        print(f"ERROR: Zero variance found in Blue spectra at rows: {bad_b.tolist()}")
        for idx in bad_b:
            print(f"  Row {idx}: ID={df_cohort.iloc[idx]['join_key']}, std={std_b_raw[idx]}")
        sys.exit(1)

    if np.any(std_g_raw == 0):
        bad_g = np.where(std_g_raw == 0)[0]
        print(f"ERROR: Zero variance found in Green spectra at rows: {bad_g.tolist()}")
        for idx in bad_g:
            print(f"  Row {idx}: ID={df_cohort.iloc[idx]['join_key']}, std={std_g_raw[idx]}")
        sys.exit(1)

    print("  Zero variance check passed: All 7,685 Blue and Green spectra have strictly positive variance.")

    # 4. Execute SNV transformation
    print("\n[4] Executing Standard Normal Variate (SNV) independently on Blue and Green...")
    X_b_snv = snv(X_b_raw)
    X_g_snv = snv(X_g_raw)
    X_bg_snv = np.hstack([X_b_snv, X_g_snv])

    print(f"  X_b_snv shape: {X_b_snv.shape}")
    print(f"  X_g_snv shape: {X_g_snv.shape}")
    print(f"  X_bg_snv shape: {X_bg_snv.shape}")

    assert X_b_snv.shape == (7685, 3648)
    assert X_g_snv.shape == (7685, 3648)
    assert X_bg_snv.shape == (7685, 7296)

    # 5. Numerical verification
    print("\n[5] Mathematical & Numerical Verification...")
    tol = 1e-6

    # Blue SNV stats
    b_row_means = np.mean(X_b_snv, axis=1)
    b_row_stds = np.std(X_b_snv, axis=1)
    b_abs_means = np.abs(b_row_means)

    b_min_abs_mean = float(np.min(b_abs_means))
    b_max_abs_mean = float(np.max(b_abs_means))
    b_min_std = float(np.min(b_row_stds))
    b_max_std = float(np.max(b_row_stds))
    b_fail_mean = int(np.sum(b_abs_means > tol))
    b_fail_std = int(np.sum(np.abs(b_row_stds - 1.0) > tol))
    b_total_fails = int(np.sum((b_abs_means > tol) | (np.abs(b_row_stds - 1.0) > tol)))

    print("  --- Blue SNV Statistics ---")
    print(f"  Minimum absolute row mean: {b_min_abs_mean:.2e}")
    print(f"  Maximum absolute row mean: {b_max_abs_mean:.2e}")
    print(f"  Minimum row standard deviation: {b_min_std:.10f}")
    print(f"  Maximum row standard deviation: {b_max_std:.10f}")
    print(f"  Tolerance: {tol}")
    print(f"  Rows failing mean tolerance: {b_fail_mean}")
    print(f"  Rows failing std tolerance: {b_fail_std}")
    print(f"  Total Blue rows failing tolerance: {b_total_fails}")

    # Green SNV stats
    g_row_means = np.mean(X_g_snv, axis=1)
    g_row_stds = np.std(X_g_snv, axis=1)
    g_abs_means = np.abs(g_row_means)

    g_min_abs_mean = float(np.min(g_abs_means))
    g_max_abs_mean = float(np.max(g_abs_means))
    g_min_std = float(np.min(g_row_stds))
    g_max_std = float(np.max(g_row_stds))
    g_fail_mean = int(np.sum(g_abs_means > tol))
    g_fail_std = int(np.sum(np.abs(g_row_stds - 1.0) > tol))
    g_total_fails = int(np.sum((g_abs_means > tol) | (np.abs(g_row_stds - 1.0) > tol)))

    print("\n  --- Green SNV Statistics ---")
    print(f"  Minimum absolute row mean: {g_min_abs_mean:.2e}")
    print(f"  Maximum absolute row mean: {g_max_abs_mean:.2e}")
    print(f"  Minimum row standard deviation: {g_min_std:.10f}")
    print(f"  Maximum row standard deviation: {g_max_std:.10f}")
    print(f"  Tolerance: {tol}")
    print(f"  Rows failing mean tolerance: {g_fail_mean}")
    print(f"  Rows failing std tolerance: {g_fail_std}")
    print(f"  Total Green rows failing tolerance: {g_total_fails}")

    # 6. Check row ordering and metadata alignment
    print("\n[6] Shape and Alignment Checks...")
    assert len(df_cohort) == 7685
    assert len(df_g_matched) == 7685
    np.testing.assert_array_equal(df_cohort['join_key'].values, df_g_matched['join_key'].values)
    print("  Join key row alignment perfectly identical between Blue and Green.")
    print("  Row ordering preserved with 0 reorderings or dropped rows.")

    # 7. Save outputs
    print("\n[7] Saving processed matrices and provenance metadata...")
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    ROOT_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    # Save as float32 for storage efficiency and standard ML usage
    X_b_snv_f32 = X_b_snv.astype(np.float32)
    X_g_snv_f32 = X_g_snv.astype(np.float32)
    X_bg_snv_f32 = X_bg_snv.astype(np.float32)

    # Save to data/processed
    np.save(PROCESSED_DIR / "snv_blue.npy", X_b_snv_f32)
    np.save(PROCESSED_DIR / "snv_green.npy", X_g_snv_f32)
    np.save(PROCESSED_DIR / "snv_bg.npy", X_bg_snv_f32)

    # Save to root processed/
    np.save(ROOT_PROCESSED_DIR / "snv_blue.npy", X_b_snv_f32)
    np.save(ROOT_PROCESSED_DIR / "snv_green.npy", X_g_snv_f32)
    np.save(ROOT_PROCESSED_DIR / "snv_bg.npy", X_bg_snv_f32)

    # Save cohort metadata aligning rows
    meta_cols_to_save = [
        'join_key', 'image_name', 'source_experiment', 'week', 'variety',
        'plant', 'leaf', 'treatment_group', 'class', 'conflict_flag',
        'conflict_status', 'is_trainable', 'plant_group', 'image_filepath',
        'resolved_image_path', 'image_exists', 'expert_score', 'chemical_test'
    ]
    df_cohort[meta_cols_to_save].to_csv(PROCESSED_DIR / "cohort_metadata.csv", index=False)
    df_cohort[meta_cols_to_save].to_csv(ROOT_PROCESSED_DIR / "cohort_metadata.csv", index=False)

    print(f"  Artifacts saved to {PROCESSED_DIR}:")
    print(f"    snv_blue.npy ({os.path.getsize(PROCESSED_DIR / 'snv_blue.npy') / (1024*1024):.1f} MB)")
    print(f"    snv_green.npy ({os.path.getsize(PROCESSED_DIR / 'snv_green.npy') / (1024*1024):.1f} MB)")
    print(f"    snv_bg.npy ({os.path.getsize(PROCESSED_DIR / 'snv_bg.npy') / (1024*1024):.1f} MB)")
    print(f"    cohort_metadata.csv ({os.path.getsize(PROCESSED_DIR / 'cohort_metadata.csv') / 1024:.1f} KB)")

    elapsed = time.time() - start_time
    print(f"\nExecution completed in {elapsed:.2f} seconds.")

    return {
        'b_min_abs_mean': b_min_abs_mean,
        'b_max_abs_mean': b_max_abs_mean,
        'b_min_std': b_min_std,
        'b_max_std': b_max_std,
        'b_total_fails': b_total_fails,
        'g_min_abs_mean': g_min_abs_mean,
        'g_max_abs_mean': g_max_abs_mean,
        'g_min_std': g_min_std,
        'g_max_std': g_max_std,
        'g_total_fails': g_total_fails,
        'b_zeros': b_zeros,
        'g_zeros': g_zeros,
        'tol': tol
    }

if __name__ == "__main__":
    main()
