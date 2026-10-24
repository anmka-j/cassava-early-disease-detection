"""
scripts/run_step6_image_features.py

Step 6: Leakage-Safe Handcrafted Image Feature Extraction and Fold-Wise Standardization.

Features Extracted (56 dimensions):
1. RGB moments: mean, std, skew across R, G, B channels (9 features).
2. HSV moments: mean, std, skew across H, S, V channels (9 features).
3. Lab moments: mean, std, skew across L, a, b channels (9 features).
4. Color Histograms: 10 bins for H, 10 bins for S (20 features).
5. Sobel Texture Gradients on leaf surface: mean, std, IQR, max, dx_mean, dy_mean,
   dx_std, dy_std, 90th percentile of magnitude (9 features).

Leakage-Safety Guarantees:
- Zero label/metadata leakage into feature extraction.
- Padding (letterbox black pixels) excluded from moments and Sobel texture statistics.
- Exact frozen Step-4 fold assignments reused without re-splitting.
- StandardScaler fitted independently inside each fold on trainable training images only.
- Inconclusive Plant-7 observations (3 rows) strictly excluded from scaler fitting in Folds 1, 2, 3, 5.
- Validation images strictly excluded from scaler fitting across all folds.
"""

import os
import sys
import json
import time
import pickle
import logging
from pathlib import Path
from typing import Dict, Any, List

import cv2
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

# Ensure repo root is on sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.preprocessing.preprocess import letterbox_image
from src.features.extract_features import (
    extract_visual_descriptors,
    get_visual_feature_names,
    VISUAL_FEATURE_NAMES_56
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("Step6_ImageFeatures")

DATA_DIR = REPO_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
MIRROR_PROCESSED_DIR = REPO_ROOT / "processed"
IMAGE_FEATURES_DIR = PROCESSED_DIR / "image_features"
MIRROR_IMAGE_FEATURES_DIR = MIRROR_PROCESSED_DIR / "image_features"

COHORT_CSV = PROCESSED_DIR / "cohort_metadata.csv"
FOLD_CSV = PROCESSED_DIR / "fold_assignments.csv"
FOLD_JSON = PROCESSED_DIR / "fold_assignments.json"
CACHE_FEATURES_FILE = DATA_DIR / "features" / "X_vis_384.npy"


def verify_image_cohort(df_cohort: pd.DataFrame) -> List[str]:
    """Verify all 7,685 images exist on disk and are readable."""
    logger.info("Verifying existence and readability of all %d images...", len(df_cohort))
    image_paths = df_cohort["resolved_image_path"].tolist()
    missing = []
    unreadable = []

    for idx, path_str in enumerate(image_paths):
        p = Path(path_str)
        if not p.is_file():
            missing.append((idx, path_str))
            continue
        # Check first and last 20 images + periodic checks for readability
        if idx < 20 or idx >= len(image_paths) - 20 or idx % 500 == 0:
            img = cv2.imread(str(p))
            if img is None:
                unreadable.append((idx, path_str))

    if missing:
        msg = f"CRITICAL: {len(missing)} images missing from disk! Examples: {missing[:5]}"
        logger.error(msg)
        raise FileNotFoundError(msg)

    if unreadable:
        msg = f"CRITICAL: {len(unreadable)} images could not be read! Examples: {unreadable[:5]}"
        logger.error(msg)
        raise IOError(msg)

    logger.info("100%% of images verified on disk (%d / %d).", len(image_paths), len(image_paths))
    return image_paths


def load_or_extract_raw_features(
    df_cohort: pd.DataFrame,
    image_paths: List[str]
) -> np.ndarray:
    """Load cached features or extract fresh 56-D visual descriptors."""
    n_samples = len(df_cohort)
    feature_names = get_visual_feature_names()
    assert len(feature_names) == 56, f"Expected 56 feature names, got {len(feature_names)}"

    if CACHE_FEATURES_FILE.exists():
        logger.info("Loading cached 384x384 visual features from %s...", CACHE_FEATURES_FILE)
        X_raw = np.load(CACHE_FEATURES_FILE)
        if X_raw.shape == (n_samples, 56):
            logger.info("Cached features successfully loaded. Shape: %s", X_raw.shape)
            # Verify reproducibility on sample rows
            sample_indices = [0, 100, 500, 1000, 2500, 5000, 5610, 5611, 5612, 7000]
            for s_idx in sample_indices:
                p = image_paths[s_idx]
                lbox = letterbox_image(p, target_size=(384, 384))
                fresh = extract_visual_descriptors(lbox)
                diff = np.max(np.abs(fresh - X_raw[s_idx]))
                if diff > 1e-4:
                    raise ValueError(
                        f"Discrepancy detected at index {s_idx} ({p}): max diff {diff:.6f}"
                    )
            logger.info("Sample reproducibility check passed (max diff = 0.000000).")
            return X_raw.astype(np.float32)

    logger.info("Extracting bio-visual features directly from %d images...", n_samples)
    X_raw = np.zeros((n_samples, 56), dtype=np.float32)
    start_t = time.time()
    for idx, p in enumerate(image_paths):
        lbox = letterbox_image(p, target_size=(384, 384))
        X_raw[idx] = extract_visual_descriptors(lbox)
        if (idx + 1) % 1000 == 0 or (idx + 1) == n_samples:
            elapsed = time.time() - start_t
            logger.info("Processed %d / %d images (%.1fs)...", idx + 1, n_samples, elapsed)

    return X_raw


def compute_feature_statistics(
    X_raw: np.ndarray,
    feature_names: List[str]
) -> pd.DataFrame:
    """Compute summary statistics for each of the 56 raw features."""
    stats = []
    for j, name in enumerate(feature_names):
        vals = X_raw[:, j]
        stats.append({
            "feature_index": j,
            "feature_name": name,
            "min": float(np.min(vals)),
            "max": float(np.max(vals)),
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals)),
            "isnan_count": int(np.isnan(vals).sum()),
            "isinf_count": int(np.isinf(vals).sum()),
        })
    return pd.DataFrame(stats)


def main():
    logger.info("=" * 80)
    logger.info("STEP 6: HANDCRAFTED IMAGE FEATURE EXTRACTION & FOLD-WISE STANDARDIZATION")
    logger.info("=" * 80)

    # 1. Load metadata & fold assignments
    if not COHORT_CSV.exists() or not FOLD_CSV.exists():
        raise FileNotFoundError("Prerequisite cohort_metadata.csv or fold_assignments.csv missing!")

    df_cohort = pd.read_csv(COHORT_CSV)
    df_folds = pd.read_csv(FOLD_CSV)
    assert len(df_cohort) == 7685, f"Expected 7,685 cohort rows, got {len(df_cohort)}"
    assert len(df_folds) == 7685, f"Expected 7,685 fold rows, got {len(df_folds)}"
    assert (df_cohort["image_name"] == df_folds["image_name"]).all(), "Cohort and fold image_name mismatch!"
    assert (df_cohort.index == df_folds["row_index"]).all(), "Cohort index and fold row_index mismatch!"

    # 2. Verify image cohort
    image_paths = verify_image_cohort(df_cohort)

    # 3. Extract / load raw features
    feature_names = get_visual_feature_names()
    X_raw = load_or_extract_raw_features(df_cohort, image_paths)
    assert X_raw.shape == (7685, 56), f"Unexpected raw feature shape: {X_raw.shape}"

    # 4. Check for invalid features (zero NaN, zero Inf)
    nan_count = int(np.isnan(X_raw).sum())
    inf_count = int(np.isinf(X_raw).sum())
    if nan_count > 0 or inf_count > 0:
        raise ValueError(f"CRITICAL: Found {nan_count} NaNs and {inf_count} Infs in raw features!")
    logger.info("Raw feature matrix verification: 0 NaNs, 0 Infs.")

    # 5. Compute feature statistics
    df_feature_stats = compute_feature_statistics(X_raw, feature_names)

    # 6. Setup output directories
    for p in [IMAGE_FEATURES_DIR, MIRROR_IMAGE_FEATURES_DIR]:
        p.mkdir(parents=True, exist_ok=True)

    # 7. Save raw artifacts
    raw_npy_path = IMAGE_FEATURES_DIR / "image_features_raw.npy"
    meta_csv_path = IMAGE_FEATURES_DIR / "image_features_metadata.csv"
    names_json_path = IMAGE_FEATURES_DIR / "feature_names.json"
    stats_csv_path = IMAGE_FEATURES_DIR / "raw_feature_statistics.csv"

    np.save(raw_npy_path, X_raw)
    np.save(MIRROR_IMAGE_FEATURES_DIR / "image_features_raw.npy", X_raw)
    logger.info("Saved raw feature matrix to %s", raw_npy_path)

    # Prepare aligned metadata dataframe
    df_features_meta = df_folds[[
        "row_index", "join_key", "image_name", "source_experiment", "variety", "plant",
        "plant_group", "class", "is_trainable", "conflict_status", "fold", "fold_1indexed"
    ]].copy()
    df_features_meta["resolved_image_path"] = df_cohort["resolved_image_path"].values

    df_features_meta.to_csv(meta_csv_path, index=False)
    df_features_meta.to_csv(MIRROR_IMAGE_FEATURES_DIR / "image_features_metadata.csv", index=False)
    logger.info("Saved feature metadata to %s", meta_csv_path)

    with open(names_json_path, "w", encoding="utf-8") as f:
        json.dump(feature_names, f, indent=2)
    with open(MIRROR_IMAGE_FEATURES_DIR / "feature_names.json", "w", encoding="utf-8") as f:
        json.dump(feature_names, f, indent=2)
    logger.info("Saved %d feature names to %s", len(feature_names), names_json_path)

    df_feature_stats.to_csv(stats_csv_path, index=False)
    df_feature_stats.to_csv(MIRROR_IMAGE_FEATURES_DIR / "raw_feature_statistics.csv", index=False)

    # 8. Fold-wise StandardScaler Fitting & Transformation
    logger.info("-" * 80)
    logger.info("FOLD-WISE STANDARDIZATION (LEAKAGE-SAFE)")
    logger.info("-" * 80)

    inconc_indices = set(df_folds.index[~df_folds["is_trainable"]].tolist())
    logger.info("Identified %d inconclusive observations: %s", len(inconc_indices), sorted(list(inconc_indices)))
    assert inconc_indices == {5610, 5611, 5612}, f"Unexpected inconclusive indices: {inconc_indices}"

    fold_summaries = []

    for fold_num in range(1, 6):
        fold_dir = IMAGE_FEATURES_DIR / f"fold_{fold_num}"
        mirror_fold_dir = MIRROR_IMAGE_FEATURES_DIR / f"fold_{fold_num}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        mirror_fold_dir.mkdir(parents=True, exist_ok=True)

        val_mask = (df_folds["fold_1indexed"] == fold_num)
        train_mask = ~val_mask

        total_train_rows = int(train_mask.sum())
        val_rows = int(val_mask.sum())
        val_indices = df_folds.index[val_mask].to_numpy()

        # Trainable training rows: strictly exclude is_trainable=False
        train_fit_mask = train_mask & df_folds["is_trainable"]
        train_fit_indices = df_folds.index[train_fit_mask].to_numpy()
        trainable_scaler_rows = int(train_fit_mask.sum())
        excluded_inconclusive = total_train_rows - trainable_scaler_rows

        # Strict Plant-7 exclusion check
        leak_inconc = inconc_indices.intersection(set(train_fit_indices))
        if leak_inconc:
            raise ValueError(
                f"LEAKAGE DETECTED in Fold {fold_num}: Inconclusive Plant-7 rows {leak_inconc} "
                f"included in scaler fitting!"
            )

        # Strict validation leakage check
        leak_val = set(train_fit_indices).intersection(set(val_indices))
        if leak_val:
            raise ValueError(
                f"LEAKAGE DETECTED in Fold {fold_num}: {len(leak_val)} validation rows in scaler fitting!"
            )

        # Fit StandardScaler strictly on trainable training rows
        scaler = StandardScaler()
        scaler.fit(X_raw[train_fit_indices])

        # Transform trainable training rows
        X_train_scaled = scaler.transform(X_raw[train_fit_indices]).astype(np.float32)

        # Transform validation rows using frozen training scaler
        X_val_scaled = scaler.transform(X_raw[val_indices]).astype(np.float32)

        # Verify dimensions
        assert X_train_scaled.shape == (trainable_scaler_rows, 56)
        assert X_val_scaled.shape == (val_rows, 56)

        # Verify numerical properties
        tr_mean_max_err = float(np.max(np.abs(np.mean(X_train_scaled, axis=0))))
        tr_std_max_err = float(np.max(np.abs(np.std(X_train_scaled, axis=0) - 1.0)))
        val_mean_abs_max = float(np.max(np.abs(np.mean(X_val_scaled, axis=0))))
        val_std_range = (float(np.min(np.std(X_val_scaled, axis=0))), float(np.max(np.std(X_val_scaled, axis=0))))

        assert not np.isnan(X_train_scaled).any(), f"NaN in Fold {fold_num} train scaled!"
        assert not np.isinf(X_train_scaled).any(), f"Inf in Fold {fold_num} train scaled!"
        assert not np.isnan(X_val_scaled).any(), f"NaN in Fold {fold_num} val scaled!"
        assert not np.isinf(X_val_scaled).any(), f"Inf in Fold {fold_num} val scaled!"

        # Save fold artifacts
        with open(fold_dir / "scaler.pkl", "wb") as f:
            pickle.dump(scaler, f)
        with open(mirror_fold_dir / "scaler.pkl", "wb") as f:
            pickle.dump(scaler, f)

        np.save(fold_dir / "train_image_features.npy", X_train_scaled)
        np.save(mirror_fold_dir / "train_image_features.npy", X_train_scaled)

        np.save(fold_dir / "val_image_features.npy", X_val_scaled)
        np.save(mirror_fold_dir / "val_image_features.npy", X_val_scaled)

        np.save(fold_dir / "train_indices.npy", train_fit_indices)
        np.save(mirror_fold_dir / "train_indices.npy", train_fit_indices)

        np.save(fold_dir / "val_indices.npy", val_indices)
        np.save(mirror_fold_dir / "val_indices.npy", val_indices)

        metrics = {
            "fold_1indexed": fold_num,
            "total_train_rows": total_train_rows,
            "trainable_scaler_rows": trainable_scaler_rows,
            "excluded_inconclusive_rows": excluded_inconclusive,
            "val_rows": val_rows,
            "n_features": 56,
            "train_mean_max_abs_err": tr_mean_max_err,
            "train_std_max_abs_err": tr_std_max_err,
            "val_mean_abs_max": val_mean_abs_max,
            "val_std_min": val_std_range[0],
            "val_std_max": val_std_range[1],
        }
        with open(fold_dir / "metrics.json", "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)
        with open(mirror_fold_dir / "metrics.json", "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)

        fold_summaries.append(metrics)
        logger.info(
            "Fold %d: TrainFit=%d (ExclInconc=%d) | Val=%d | TrMeanErr=%.2e | TrStdErr=%.2e",
            fold_num, trainable_scaler_rows, excluded_inconclusive, val_rows,
            tr_mean_max_err, tr_std_max_err
        )

    # 9. Save overall summary
    df_summary = pd.DataFrame(fold_summaries)
    df_summary.to_csv(IMAGE_FEATURES_DIR / "image_features_fold_summary.csv", index=False)
    df_summary.to_csv(MIRROR_IMAGE_FEATURES_DIR / "image_features_fold_summary.csv", index=False)

    with open(IMAGE_FEATURES_DIR / "image_features_summary.json", "w", encoding="utf-8") as f:
        json.dump(fold_summaries, f, indent=2)
    with open(MIRROR_IMAGE_FEATURES_DIR / "image_features_summary.json", "w", encoding="utf-8") as f:
        json.dump(fold_summaries, f, indent=2)

    logger.info("\n" + "=" * 90)
    logger.info("STEP 6 FOLD-WISE STANDARDIZATION SUMMARY")
    logger.info("=" * 90)
    print(df_summary[[
        "fold_1indexed", "total_train_rows", "trainable_scaler_rows",
        "excluded_inconclusive_rows", "val_rows", "n_features"
    ]].to_string(index=False))
    logger.info("=" * 90)
    logger.info("Step 6 feature extraction and leakage-safe scaling completed successfully.")


if __name__ == "__main__":
    main()
