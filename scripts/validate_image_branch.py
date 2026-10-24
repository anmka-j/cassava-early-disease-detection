"""
scripts/validate_image_branch.py

Strict validation script to benchmark and compare image input sizes:
1. 384x384 (aspect-ratio preserving letterbox padding)
2. 512x512 (aspect-ratio preserving letterbox padding)

Under identical:
- 7,685 eligible samples and resolved labels
- 5 identical StratifiedGroupKFold plant-grouped folds (seed=42)
- Same vision architecture: bio-visual descriptors (extract_visual_descriptors)
- Same training procedure: leakage-safe StandardScaler fitted strictly per fold
- Same classifier and random seed: LogisticRegression(max_iter=300, random_state=42)
- Zero metadata features (no chemical_test, expert_score, treatment_group, folder name)

Reports Overall Macro F1 and Early-Stage Macro F1 for every fold and mean ± SD.
Determines whether 384x384 or 512x512 gives the better and more reliable image branch.
"""

import os
import sys
import time
from pathlib import Path
from typing import Tuple, List
import concurrent.futures
import cv2
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

# Add repository root to path
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.preprocessing.preprocess import (
    load_and_align_datasets,
    resolve_label_conflicts,
    get_early_stage_mask,
    create_plant_grouped_splits,
)
from src.features.extract_features import extract_visual_descriptors
from src.utils.helpers import get_logger

logger = get_logger("ImageValidation")


def letterbox_loaded_image(
    img_rgb: np.ndarray,
    target_size: Tuple[int, int] = (384, 384),
    pad_color: Tuple[int, int, int] = (0, 0, 0)
) -> np.ndarray:
    """Preprocess image with aspect-ratio preserving resize and symmetric zero-padding."""
    h, w = img_rgb.shape[:2]
    target_h, target_w = target_size
    scale = min(target_w / w, target_h / h)
    new_w = int(round(w * scale))
    new_h = int(round(h * scale))

    resized = cv2.resize(
        img_rgb, (new_w, new_h),
        interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    )

    pad_top = (target_h - new_h) // 2
    pad_bottom = target_h - new_h - pad_top
    pad_left = (target_w - new_w) // 2
    pad_right = target_w - new_w - pad_left

    return cv2.copyMakeBorder(
        resized, pad_top, pad_bottom, pad_left, pad_right,
        cv2.BORDER_CONSTANT, value=pad_color
    )


def process_single_image(args: Tuple[int, str]) -> Tuple[int, np.ndarray, np.ndarray]:
    """Worker function to read one image and extract both 384 and 512 descriptors."""
    idx, image_path = args
    img = cv2.imread(str(image_path))
    if img is None:
        return idx, np.zeros(56, dtype=np.float32), np.zeros(56, dtype=np.float32)

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # 384x384 letterbox
    lbox_384 = letterbox_loaded_image(img_rgb, target_size=(384, 384))
    f384 = extract_visual_descriptors(lbox_384)

    # 512x512 letterbox
    lbox_512 = letterbox_loaded_image(img_rgb, target_size=(512, 512))
    f512 = extract_visual_descriptors(lbox_512)

    return idx, f384, f512


def extract_or_load_features(
    image_paths: List[str],
    cache_dir: Path,
    max_workers: int = 12
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract or load cached visual features for 384 and 512 resolutions."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_384 = cache_dir / "X_vis_384.npy"
    cache_512 = cache_dir / "X_vis_512.npy"

    n_samples = len(image_paths)

    if cache_384.exists() and cache_512.exists():
        logger.info(f"Loading cached image features from {cache_dir}...")
        X_384 = np.load(cache_384)
        X_512 = np.load(cache_512)
        if len(X_384) == n_samples and len(X_512) == n_samples:
            logger.info(f"Loaded {n_samples} feature vectors for both 384x384 and 512x512.")
            return X_384, X_512

    logger.info(f"Extracting bio-visual descriptors for {n_samples} images using {max_workers} workers...")
    start_t = time.time()

    X_384 = np.zeros((n_samples, 56), dtype=np.float32)
    X_512 = np.zeros((n_samples, 56), dtype=np.float32)

    tasks = [(i, p) for i, p in enumerate(image_paths)]
    completed = 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        for idx, f384, f512 in executor.map(process_single_image, tasks, chunksize=32):
            X_384[idx] = f384
            X_512[idx] = f512
            completed += 1
            if completed % 1000 == 0 or completed == n_samples:
                elapsed = time.time() - start_t
                logger.info(f"Extracted {completed}/{n_samples} images ({elapsed:.1f}s, {elapsed/completed*1000:.1f} ms/img)...")

    # Clean any NaNs or Infs
    X_384 = np.nan_to_num(X_384, nan=0.0, posinf=0.0, neginf=0.0)
    X_512 = np.nan_to_num(X_512, nan=0.0, posinf=0.0, neginf=0.0)

    # Save to cache
    np.save(cache_384, X_384)
    np.save(cache_512, X_512)
    logger.info(f"Saved extracted features to {cache_dir}.")

    return X_384, X_512


def run_image_validation(
    raw_dir: str = "D:/Cassava Research/Cassava_Cleaned",
    seed: int = 42,
    max_workers: int = 12
):
    start_time = time.time()
    logger.info("=" * 80)
    logger.info("STARTING STRICT IMAGE BRANCH VALIDATION (384x384 vs 512x512)")
    logger.info("=" * 80)

    # 1. Load and align datasets
    logger.info("Step 1: Loading aligned dataset...")
    df_aligned, _, _, _ = load_and_align_datasets(raw_dir)
    assert len(df_aligned) == 7685, f"Expected 7,685 samples, got {len(df_aligned)}"

    # 2. Conflict adjudication
    logger.info("Step 2: Resolving label conflicts individually...")
    conflicts_path = os.path.join(raw_dir, "class_label_conflicts_for_review.csv")
    df_aligned = resolve_label_conflicts(df_aligned, conflicts_path)

    # 3. Splits and masks
    logger.info("Step 3: Creating 5 plant-grouped StratifiedGroupKFold splits (seed=%d)...", seed)
    splits = create_plant_grouped_splits(df_aligned, n_splits=5, random_state=seed)
    y_all = df_aligned['class'].values
    trainable_mask = df_aligned['is_trainable'].values
    early_mask = get_early_stage_mask(df_aligned)

    # 4. Extract or load features
    logger.info("Step 4: Extracting/loading 384x384 and 512x512 bio-visual features...")
    cache_dir = REPO_ROOT / "data" / "features"
    image_paths = df_aligned['resolved_image_path'].tolist()
    X_384, X_512 = extract_or_load_features(image_paths, cache_dir, max_workers=max_workers)

    # STRICT ASSERTIONS
    assert X_384.shape == (7685, 56), f"Unexpected shape for X_384: {X_384.shape}"
    assert X_512.shape == (7685, 56), f"Unexpected shape for X_512: {X_512.shape}"
    logger.info(f"Feature matrix shapes verified: 384={X_384.shape}, 512={X_512.shape}. Zero metadata inputs.")

    # 5. Cross-validation evaluation
    results_384 = {'overall_f1': [], 'early_f1': []}
    results_512 = {'overall_f1': [], 'early_f1': []}
    fold_details = []

    print("\n" + "=" * 95)
    print(f"{'Fold':<6} | {'Train / Val':<15} | {'Image Branch: 384x384':<32} | {'Image Branch: 512x512':<32}")
    print(f"{'':<6} | {'Samples':<15} | {'Overall F1':<15} {'Early F1':<15} | {'Overall F1':<15} {'Early F1':<15}")
    print("=" * 95)

    for fold_idx, (train_idx, val_idx) in enumerate(splits):
        train_idx_safe = [i for i in train_idx if trainable_mask[i]]

        y_tr = y_all[train_idx_safe]
        y_va = y_all[val_idx]
        val_early_subset = early_mask[val_idx]

        # --- 384x384 Branch ---
        scaler_384 = StandardScaler()
        X_tr_384 = scaler_384.fit_transform(X_384[train_idx_safe])
        X_va_384 = scaler_384.transform(X_384[val_idx])

        clf_384 = LogisticRegression(max_iter=300, random_state=seed)
        clf_384.fit(X_tr_384, y_tr)
        preds_384 = clf_384.predict(X_va_384)

        f1_ov_384 = f1_score(y_va, preds_384, average='macro')
        f1_ea_384 = f1_score(y_va[val_early_subset], preds_384[val_early_subset], average='macro')
        results_384['overall_f1'].append(f1_ov_384)
        results_384['early_f1'].append(f1_ea_384)

        # --- 512x512 Branch ---
        scaler_512 = StandardScaler()
        X_tr_512 = scaler_512.fit_transform(X_512[train_idx_safe])
        X_va_512 = scaler_512.transform(X_512[val_idx])

        clf_512 = LogisticRegression(max_iter=300, random_state=seed)
        clf_512.fit(X_tr_512, y_tr)
        preds_512 = clf_512.predict(X_va_512)

        f1_ov_512 = f1_score(y_va, preds_512, average='macro')
        f1_ea_512 = f1_score(y_va[val_early_subset], preds_512[val_early_subset], average='macro')
        results_512['overall_f1'].append(f1_ov_512)
        results_512['early_f1'].append(f1_ea_512)

        fold_str = f"Fold {fold_idx + 1}"
        sample_str = f"{len(train_idx_safe)} / {len(val_idx)}"
        print(
            f"{fold_str:<6} | {sample_str:<15} | "
            f"{f1_ov_384:<15.4f} {f1_ea_384:<15.4f} | "
            f"{f1_ov_512:<15.4f} {f1_ea_512:<15.4f}"
        )

        fold_details.append({
            'fold': fold_idx + 1,
            'n_train': len(train_idx_safe),
            'n_val': len(val_idx),
            'n_val_early': int(val_early_subset.sum()),
            '384_overall_f1': float(f1_ov_384),
            '384_early_f1': float(f1_ea_384),
            '512_overall_f1': float(f1_ov_512),
            '512_early_f1': float(f1_ea_512),
        })

    # Summary Statistics
    mean_ov_384 = float(np.mean(results_384['overall_f1']))
    std_ov_384_pop = float(np.std(results_384['overall_f1']))
    std_ov_384_sample = float(np.std(results_384['overall_f1'], ddof=1))

    mean_ea_384 = float(np.mean(results_384['early_f1']))
    std_ea_384_pop = float(np.std(results_384['early_f1']))
    std_ea_384_sample = float(np.std(results_384['early_f1'], ddof=1))

    mean_ov_512 = float(np.mean(results_512['overall_f1']))
    std_ov_512_pop = float(np.std(results_512['overall_f1']))
    std_ov_512_sample = float(np.std(results_512['overall_f1'], ddof=1))

    mean_ea_512 = float(np.mean(results_512['early_f1']))
    std_ea_512_pop = float(np.std(results_512['early_f1']))
    std_ea_512_sample = float(np.std(results_512['early_f1'], ddof=1))

    print("-" * 95)
    print(
        f"{'Mean ± SD (pop)':<24} | "
        f"{mean_ov_384:.4f} ± {std_ov_384_pop:.4f}   {mean_ea_384:.4f} ± {std_ea_384_pop:.4f} | "
        f"{mean_ov_512:.4f} ± {std_ov_512_pop:.4f}   {mean_ea_512:.4f} ± {std_ea_512_pop:.4f}"
    )
    print(
        f"{'Mean ± SD (sample)':<24} | "
        f"{mean_ov_384:.4f} ± {std_ov_384_sample:.4f}   {mean_ea_384:.4f} ± {std_ea_384_sample:.4f} | "
        f"{mean_ov_512:.4f} ± {std_ov_512_sample:.4f}   {mean_ea_512:.4f} ± {std_ea_512_sample:.4f}"
    )
    print("=" * 95)

    elapsed = time.time() - start_time
    print(f"\nTotal execution time: {elapsed:.1f} seconds.")

    return {
        'fold_details': fold_details,
        'size_384': {
            'overall_mean': mean_ov_384,
            'overall_std_pop': std_ov_384_pop,
            'overall_std_sample': std_ov_384_sample,
            'early_mean': mean_ea_384,
            'early_std_pop': std_ea_384_pop,
            'early_std_sample': std_ea_384_sample,
            'folds_overall': results_384['overall_f1'],
            'folds_early': results_384['early_f1'],
        },
        'size_512': {
            'overall_mean': mean_ov_512,
            'overall_std_pop': std_ov_512_pop,
            'overall_std_sample': std_ov_512_sample,
            'early_mean': mean_ea_512,
            'early_std_pop': std_ea_512_pop,
            'early_std_sample': std_ea_512_sample,
            'folds_overall': results_512['overall_f1'],
            'folds_early': results_512['early_f1'],
        }
    }


if __name__ == "__main__":
    run_image_validation()
