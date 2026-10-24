"""
scripts/run_step7_multimodal.py

Step 7: Multimodal Early Fusion (76-D) + Multinomial Logistic Regression.

Inputs:
- Spectral: Step 5 fold-specific 20 PLS latent features from data/processed/pls_da/
- Image: Step 6 fold-specific 56 standardized visual descriptors from data/processed/image_features/
- Total fused dimensions: 20 + 56 = 76 features.

Classifier:
- Multinomial LogisticRegression(max_iter=300, random_state=42)

Leakage-Safety & Isolation Guarantees:
- Exact frozen Step-4 plant-grouped folds reused.
- 0% train/validation row overlap and 0% plant-group overlap.
- Plant-7 inconclusive observations (3 rows) strictly excluded from all training.
- In Fold 4, Plant-7 observations are retained in validation for audit tracking.
- Preprocessing and feature scalers strictly frozen from Step 5 and Step 6.
- Zero hyperparameter tuning or threshold adjustment on validation splits.
"""

import os
import sys
import json
import time
import pickle
import inspect
import logging
from pathlib import Path
from typing import Dict, Any, List

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.preprocessing.preprocess import get_early_stage_mask

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("Step7_Multimodal")

DATA_DIR = REPO_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
MIRROR_PROCESSED_DIR = REPO_ROOT / "processed"

PLS_DA_DIR = PROCESSED_DIR / "pls_da"
IMAGE_FEATURES_DIR = PROCESSED_DIR / "image_features"
MULTIMODAL_DIR = PROCESSED_DIR / "multimodal"
MIRROR_MULTIMODAL_DIR = MIRROR_PROCESSED_DIR / "multimodal"

COHORT_CSV = PROCESSED_DIR / "cohort_metadata.csv"
FOLD_CSV = PROCESSED_DIR / "fold_assignments.csv"
INCONC_INDICES = {5610, 5611, 5612}


def get_configured_logistic_regression(seed: int = 42, max_iter: int = 300) -> LogisticRegression:
    """Instantiate LogisticRegression with multinomial behavior in an sklearn-version-compatible manner."""
    lr_kwargs: Dict[str, Any] = {
        "max_iter": max_iter,
        "random_state": seed,
    }
    sig = inspect.signature(LogisticRegression.__init__)
    if "multi_class" in sig.parameters:
        lr_kwargs["multi_class"] = "multinomial"
    return LogisticRegression(**lr_kwargs)


def run_step7_multimodal():
    logger.info("=" * 80)
    logger.info("STEP 7: MULTIMODAL EARLY FUSION (76-D) + LOGISTIC REGRESSION")
    logger.info("=" * 80)

    # 1. Verify prerequisite artifacts
    for p in [COHORT_CSV, FOLD_CSV, PLS_DA_DIR, IMAGE_FEATURES_DIR]:
        if not p.exists():
            raise FileNotFoundError(f"Prerequisite artifact missing: {p}")

    df_cohort = pd.read_csv(COHORT_CSV)
    df_folds = pd.read_csv(FOLD_CSV)
    assert len(df_cohort) == 7685, f"Expected 7,685 cohort rows, got {len(df_cohort)}"
    assert len(df_folds) == 7685, f"Expected 7,685 fold rows, got {len(df_folds)}"
    assert (df_cohort["image_name"] == df_folds["image_name"]).all()
    assert (df_cohort.index == df_folds["row_index"]).all()

    early_mask = get_early_stage_mask(df_cohort)
    logger.info("Early-stage mask contains %d observations (47.0%% HLT + asymptomatic CBSD/CMD).", early_mask.sum())

    # Create destination directories
    for p in [MULTIMODAL_DIR, MIRROR_MULTIMODAL_DIR]:
        p.mkdir(parents=True, exist_ok=True)

    fold_metrics_list = []
    baseline_comparisons = {
        "spectral_only": {"acc": [], "macro_f1": [], "early_f1": []},
        "image_only": {"acc": [], "macro_f1": [], "early_f1": []},
        "multimodal": {"acc": [], "macro_f1": [], "early_f1": []},
    }

    # 2. Iterate across 5 frozen folds
    for fold_num in range(1, 6):
        logger.info("-" * 80)
        logger.info("PROCESSING FOLD %d / 5", fold_num)
        logger.info("-" * 80)

        fold_dir = MULTIMODAL_DIR / f"fold_{fold_num}"
        mirror_fold_dir = MIRROR_MULTIMODAL_DIR / f"fold_{fold_num}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        mirror_fold_dir.mkdir(parents=True, exist_ok=True)

        pls_fold_dir = PLS_DA_DIR / f"fold_{fold_num}"
        img_fold_dir = IMAGE_FEATURES_DIR / f"fold_{fold_num}"

        # Load indices
        tr_idx_pls = np.load(pls_fold_dir / "train_indices.npy")
        va_idx_pls = np.load(pls_fold_dir / "val_indices.npy")
        tr_idx_img = np.load(img_fold_dir / "train_indices.npy")
        va_idx_img = np.load(img_fold_dir / "val_indices.npy")

        # Verify strict index alignment between spectral and image representations
        assert np.array_equal(tr_idx_pls, tr_idx_img), f"Fold {fold_num} train indices mismatch between PLS and Image!"
        assert np.array_equal(va_idx_pls, va_idx_img), f"Fold {fold_num} val indices mismatch between PLS and Image!"

        train_indices = tr_idx_pls
        val_indices = va_idx_pls
        n_train_fit = len(train_indices)
        n_val = len(val_indices)

        # Plant-7 and trainability checks
        leak_inconc = INCONC_INDICES.intersection(set(train_indices))
        if leak_inconc:
            raise ValueError(f"CRITICAL LEAKAGE in Fold {fold_num}: Inconclusive Plant-7 rows {leak_inconc} in training!")

        trainable_train_flags = df_folds.loc[train_indices, "is_trainable"]
        assert trainable_train_flags.all(), f"Fold {fold_num} contains non-trainable rows in training indices!"

        # In Fold 4, Plant-7 is in validation
        inconc_in_val = len(INCONC_INDICES.intersection(set(val_indices)))
        if fold_num == 4:
            assert inconc_in_val == 3, f"Expected 3 inconclusive in Fold 4 val, got {inconc_in_val}"
            assert n_train_fit == 6125
            assert n_val == 1560
        else:
            assert inconc_in_val == 0
            assert n_train_fit in [6141, 6218, 6131, 6113]

        # Load spectral features (20-D) and standardized image features (56-D)
        tr_pls = np.load(pls_fold_dir / "train_pls.npy")
        va_pls = np.load(pls_fold_dir / "val_pls.npy")
        tr_img = np.load(img_fold_dir / "train_image_features.npy")
        va_img = np.load(img_fold_dir / "val_image_features.npy")

        assert tr_pls.shape == (n_train_fit, 20), f"Expected tr_pls ({n_train_fit}, 20), got {tr_pls.shape}"
        assert va_pls.shape == (n_val, 20), f"Expected va_pls ({n_val}, 20), got {va_pls.shape}"
        assert tr_img.shape == (n_train_fit, 56), f"Expected tr_img ({n_train_fit}, 56), got {tr_img.shape}"
        assert va_img.shape == (n_val, 56), f"Expected va_img ({n_val}, 56), got {va_img.shape}"

        # Early multimodal concatenation: 20 + 56 = 76 features
        fused_train = np.hstack([tr_pls, tr_img]).astype(np.float32)
        fused_val = np.hstack([va_pls, va_img]).astype(np.float32)
        assert fused_train.shape == (n_train_fit, 76), f"Unexpected fused train shape: {fused_train.shape}"
        assert fused_val.shape == (n_val, 76), f"Unexpected fused val shape: {fused_val.shape}"
        assert not np.isnan(fused_train).any() and not np.isinf(fused_train).any()
        assert not np.isnan(fused_val).any() and not np.isinf(fused_val).any()

        y_train = df_folds.loc[train_indices, "class"].values
        y_val = df_folds.loc[val_indices, "class"].values
        va_early_mask = early_mask[val_indices]

        # -------------------------------------------------------------
        # Fit Multimodal Multinomial Logistic Regression
        # -------------------------------------------------------------
        t0 = time.time()
        clf_multi = get_configured_logistic_regression(seed=42, max_iter=300)
        clf_multi.fit(fused_train, y_train)
        fit_time = time.time() - t0

        preds_multi = clf_multi.predict(fused_val)
        probs_multi = clf_multi.predict_proba(fused_val).astype(np.float32)

        assert len(preds_multi) == n_val
        assert probs_multi.shape == (n_val, 3)
        assert np.array_equal(clf_multi.classes_, np.array([1, 2, 3]))

        # Calculate metrics
        acc = float(accuracy_score(y_val, preds_multi))
        macro_f1 = float(f1_score(y_val, preds_multi, average="macro"))
        early_f1 = float(f1_score(y_val[va_early_mask], preds_multi[va_early_mask], average="macro"))
        early_acc = float(accuracy_score(y_val[va_early_mask], preds_multi[va_early_mask]))

        cls_report = classification_report(y_val, preds_multi, labels=[1, 2, 3], output_dict=True)
        cm = confusion_matrix(y_val, preds_multi, labels=[1, 2, 3]).tolist()

        # Fold 4 trainable subset (excluding the 3 inconclusive Plant-7 rows)
        if fold_num == 4:
            val_trainable_mask = df_folds.loc[val_indices, "is_trainable"].values
            acc_trainable = float(accuracy_score(y_val[val_trainable_mask], preds_multi[val_trainable_mask]))
            macro_f1_trainable = float(f1_score(y_val[val_trainable_mask], preds_multi[val_trainable_mask], average="macro"))
        else:
            acc_trainable = acc
            macro_f1_trainable = macro_f1

        # Save fold artifacts
        for d in [fold_dir, mirror_fold_dir]:
            with open(d / "model.pkl", "wb") as f:
                pickle.dump(clf_multi, f)
            np.save(d / "train_indices.npy", train_indices)
            np.save(d / "val_indices.npy", val_indices)
            np.save(d / "fused_train.npy", fused_train)
            np.save(d / "fused_val.npy", fused_val)
            np.save(d / "predictions.npy", preds_multi)
            np.save(d / "probabilities.npy", probs_multi)

        fold_metrics = {
            "fold_1indexed": fold_num,
            "train_fit_rows": n_train_fit,
            "val_rows": n_val,
            "inconclusive_in_val": inconc_in_val,
            "accuracy": acc,
            "macro_f1": macro_f1,
            "early_stage_macro_f1": early_f1,
            "early_stage_accuracy": early_acc,
            "trainable_val_accuracy": acc_trainable,
            "trainable_val_macro_f1": macro_f1_trainable,
            "class_1_f1": float(cls_report["1"]["f1-score"]),
            "class_1_precision": float(cls_report["1"]["precision"]),
            "class_1_recall": float(cls_report["1"]["recall"]),
            "class_2_f1": float(cls_report["2"]["f1-score"]),
            "class_2_precision": float(cls_report["2"]["precision"]),
            "class_2_recall": float(cls_report["2"]["recall"]),
            "class_3_f1": float(cls_report["3"]["f1-score"]),
            "class_3_precision": float(cls_report["3"]["precision"]),
            "class_3_recall": float(cls_report["3"]["recall"]),
            "confusion_matrix": cm,
            "fit_time_seconds": round(fit_time, 3),
        }

        with open(fold_dir / "metrics.json", "w", encoding="utf-8") as f:
            json.dump(fold_metrics, f, indent=2)
        with open(mirror_fold_dir / "metrics.json", "w", encoding="utf-8") as f:
            json.dump(fold_metrics, f, indent=2)

        fold_metrics_list.append(fold_metrics)
        baseline_comparisons["multimodal"]["acc"].append(acc)
        baseline_comparisons["multimodal"]["macro_f1"].append(macro_f1)
        baseline_comparisons["multimodal"]["early_f1"].append(early_f1)

        # -------------------------------------------------------------
        # Baseline Evaluations for Comparison (Spectral-only & Image-only)
        # -------------------------------------------------------------
        clf_spec = get_configured_logistic_regression(seed=42, max_iter=300)
        clf_spec.fit(tr_pls, y_train)
        preds_spec = clf_spec.predict(va_pls)
        baseline_comparisons["spectral_only"]["acc"].append(accuracy_score(y_val, preds_spec))
        baseline_comparisons["spectral_only"]["macro_f1"].append(f1_score(y_val, preds_spec, average="macro"))
        baseline_comparisons["spectral_only"]["early_f1"].append(f1_score(y_val[va_early_mask], preds_spec[va_early_mask], average="macro"))

        clf_img = get_configured_logistic_regression(seed=42, max_iter=300)
        clf_img.fit(tr_img, y_train)
        preds_img = clf_img.predict(va_img)
        baseline_comparisons["image_only"]["acc"].append(accuracy_score(y_val, preds_img))
        baseline_comparisons["image_only"]["macro_f1"].append(f1_score(y_val, preds_img, average="macro"))
        baseline_comparisons["image_only"]["early_f1"].append(f1_score(y_val[va_early_mask], preds_img[va_early_mask], average="macro"))

        logger.info(
            "Fold %d: Acc=%.4f (%.2f%%) | Macro F1=%.4f | Early-Stage Macro F1=%.4f (Fit: %.2fs)",
            fold_num, acc, acc * 100, macro_f1, early_f1, fit_time
        )
        logger.info("Fold %d Confusion Matrix (Rows=True, Cols=Pred: HLT, CBSD, CMD):\n%s", fold_num, np.array(cm))

    # 3. Overall Summary Calculation
    df_fold_summary = pd.DataFrame(fold_metrics_list)
    df_fold_summary.to_csv(MULTIMODAL_DIR / "multimodal_fold_summary.csv", index=False)
    df_fold_summary.to_csv(MIRROR_MULTIMODAL_DIR / "multimodal_fold_summary.csv", index=False)

    accs = df_fold_summary["accuracy"].to_numpy()
    mf1s = df_fold_summary["macro_f1"].to_numpy()
    ef1s = df_fold_summary["early_stage_macro_f1"].to_numpy()

    overall_summary = {
        "n_folds": 5,
        "total_dataset_observations": 7685,
        "total_trainable_observations": 7682,
        "total_inconclusive_observations": 3,
        "fused_dimensions": 76,
        "spectral_dimensions": 20,
        "image_dimensions": 56,
        "accuracy_mean": float(np.mean(accs)),
        "accuracy_std": float(np.std(accs)),
        "macro_f1_mean": float(np.mean(mf1s)),
        "macro_f1_std": float(np.std(mf1s)),
        "early_stage_macro_f1_mean": float(np.mean(ef1s)),
        "early_stage_macro_f1_std": float(np.std(ef1s)),
        "per_class_summary": {
            "HLT": {
                "f1_mean": float(df_fold_summary["class_1_f1"].mean()),
                "precision_mean": float(df_fold_summary["class_1_precision"].mean()),
                "recall_mean": float(df_fold_summary["class_1_recall"].mean()),
            },
            "CBSD": {
                "f1_mean": float(df_fold_summary["class_2_f1"].mean()),
                "precision_mean": float(df_fold_summary["class_2_precision"].mean()),
                "recall_mean": float(df_fold_summary["class_2_recall"].mean()),
            },
            "CMD": {
                "f1_mean": float(df_fold_summary["class_3_f1"].mean()),
                "precision_mean": float(df_fold_summary["class_3_precision"].mean()),
                "recall_mean": float(df_fold_summary["class_3_recall"].mean()),
            },
        },
        "baseline_comparison": {
            "Spectral_Only_PLS20_LR": {
                "accuracy": f"{np.mean(baseline_comparisons['spectral_only']['acc']):.4f} +/- {np.std(baseline_comparisons['spectral_only']['acc']):.4f}",
                "macro_f1": f"{np.mean(baseline_comparisons['spectral_only']['macro_f1']):.4f} +/- {np.std(baseline_comparisons['spectral_only']['macro_f1']):.4f}",
                "early_macro_f1": f"{np.mean(baseline_comparisons['spectral_only']['early_f1']):.4f} +/- {np.std(baseline_comparisons['spectral_only']['early_f1']):.4f}",
            },
            "Image_Only_56_LR": {
                "accuracy": f"{np.mean(baseline_comparisons['image_only']['acc']):.4f} +/- {np.std(baseline_comparisons['image_only']['acc']):.4f}",
                "macro_f1": f"{np.mean(baseline_comparisons['image_only']['macro_f1']):.4f} +/- {np.std(baseline_comparisons['image_only']['macro_f1']):.4f}",
                "early_macro_f1": f"{np.mean(baseline_comparisons['image_only']['early_f1']):.4f} +/- {np.std(baseline_comparisons['image_only']['early_f1']):.4f}",
            },
            "Multimodal_76_LR": {
                "accuracy": f"{np.mean(baseline_comparisons['multimodal']['acc']):.4f} +/- {np.std(baseline_comparisons['multimodal']['acc']):.4f}",
                "macro_f1": f"{np.mean(baseline_comparisons['multimodal']['macro_f1']):.4f} +/- {np.std(baseline_comparisons['multimodal']['macro_f1']):.4f}",
                "early_macro_f1": f"{np.mean(baseline_comparisons['multimodal']['early_f1']):.4f} +/- {np.std(baseline_comparisons['multimodal']['early_f1']):.4f}",
            },
        }
    }

    with open(MULTIMODAL_DIR / "multimodal_summary.json", "w", encoding="utf-8") as f:
        json.dump(overall_summary, f, indent=2)
    with open(MIRROR_MULTIMODAL_DIR / "multimodal_summary.json", "w", encoding="utf-8") as f:
        json.dump(overall_summary, f, indent=2)

    logger.info("=" * 90)
    logger.info("STEP 7 MULTIMODAL EVALUATION COMPLETED")
    logger.info("=" * 90)
    logger.info("Overall Accuracy: %.4f +/- %.4f", overall_summary["accuracy_mean"], overall_summary["accuracy_std"])
    logger.info("Overall Macro F1: %.4f +/- %.4f", overall_summary["macro_f1_mean"], overall_summary["macro_f1_std"])
    logger.info("Early-Stage Macro F1: %.4f +/- %.4f", overall_summary["early_stage_macro_f1_mean"], overall_summary["early_stage_macro_f1_std"])
    logger.info("=" * 90)

    return overall_summary


if __name__ == "__main__":
    run_step7_multimodal()
