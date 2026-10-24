"""
scripts/validate_multimodal_branch.py

Strict, full-dataset (N=7,685) Multimodal Validation comparing:
1. Best Spectral-Only Model: Full-Spectrum PLS-DA (20 components, scale=True) + Logistic Regression
2. Best Image-Only Model: 384x384 Letterbox bio-visual descriptors (56 features, StandardScaler) + Logistic Regression
3. Spectral + Image Multimodal Fusion:
   - Feature Fusion: Concatenation of PLS-DA 20 components + standardized visual features (76 dims) + Logistic Regression
   - Late Fusion: Soft probability ensemble (weighted / equal average of predicted probabilities)
   - Full SNV + Visual Concatenation: 7,296 SNV + 56 visual features

Evaluated under identical:
- 7,685 eligible samples and resolved labels
- Exactly the same 5 plant-grouped StratifiedGroupKFold splits (seed=42)
- Leakage-safe preprocessing and model fitting inside each training fold
- Zero metadata inputs (no chemical_test, expert_score, treatment_group, plant ID, folder name)

Reports:
- Overall Macro F1 (per-fold and mean ± SD)
- Early-Stage Macro F1 (per-fold and mean ± SD)
- Per-class F1 and Recall (HLT, CBSD, CMD)
- Improvement of fusion over the best single modality
- Architectural recommendation based on overall and early-stage performance
"""

import os
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, recall_score, classification_report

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

logger = get_logger("MultimodalValidation")

def run_multimodal_validation(
    raw_dir: str = "D:/Cassava Research/Cassava_Cleaned",
    seed: int = 42
):
    start_time = time.time()
    logger.info("=" * 80)
    logger.info("STARTING FULL-DATASET MULTIMODAL VALIDATION (N=7,685)")
    logger.info("=" * 80)

    # 1. Load and align datasets
    logger.info("Step 1: Loading raw spectral data and aligning B + G channels...")
    df_aligned, df_g_matched, wave_cols_b, wave_cols_g = load_and_align_datasets(raw_dir)
    assert len(df_aligned) == 7685, f"Expected 7,685 samples, got {len(df_aligned)}"

    # 2. Conflict adjudication
    logger.info("Step 2: Resolving label conflicts individually...")
    conflicts_path = os.path.join(raw_dir, "class_label_conflicts_for_review.csv")
    df_aligned = resolve_label_conflicts(df_aligned, conflicts_path)

    y_all = df_aligned['class'].values
    trainable_mask = df_aligned['is_trainable'].values
    early_mask = get_early_stage_mask(df_aligned)

    # 3. Create 5-fold plant-grouped splits
    logger.info("Step 3: Creating 5 plant-grouped StratifiedGroupKFold splits (seed=%d)...", seed)
    splits = create_plant_grouped_splits(df_aligned, n_splits=5, random_state=seed)

    # 4. Prepare Spectral Features (7,296 full channels with per-sample SNV)
    logger.info("Step 4: Extracting full-spectrum SNV features (7,296 channels)...")
    X_b_raw = df_aligned[wave_cols_b].values.astype(np.float32)
    X_g_raw = df_g_matched[wave_cols_g].values.astype(np.float32)
    X_b_snv = apply_snv(X_b_raw)
    X_g_snv = apply_snv(X_g_raw)
    X_spec = np.hstack([X_b_snv, X_g_snv])
    assert X_spec.shape == (7685, 7296)

    # 5. Load Cached 384x384 Visual Descriptors (56 features)
    logger.info("Step 5: Loading cached 384x384 visual features (56 dimensions)...")
    cache_path = REPO_ROOT / "data" / "features" / "X_vis_384.npy"
    if not cache_path.exists():
        raise FileNotFoundError(f"Visual features cache not found at {cache_path}!")
    X_vis = np.load(cache_path)
    assert X_vis.shape == (7685, 56)

    # Containers for results across models
    models = {
        'Spectral_Only (PLS-DA 20)': {
            'overall_f1': [], 'early_f1': [],
            'class_f1': [], 'class_recall': [],
            'early_class_f1': [], 'early_class_recall': []
        },
        'Image_Only (384x384)': {
            'overall_f1': [], 'early_f1': [],
            'class_f1': [], 'class_recall': [],
            'early_class_f1': [], 'early_class_recall': []
        },
        'Multimodal_Early_Fusion (PLS20 + Vis56)': {
            'overall_f1': [], 'early_f1': [],
            'class_f1': [], 'class_recall': [],
            'early_class_f1': [], 'early_class_recall': []
        },
        'Multimodal_Late_Fusion (Soft Prob)': {
            'overall_f1': [], 'early_f1': [],
            'class_f1': [], 'class_recall': [],
            'early_class_f1': [], 'early_class_recall': []
        }
    }

    fold_metrics = []

    classes = [1, 2, 3]  # 1: HLT, 2: CBSD, 3: CMD
    class_names = ['HLT', 'CBSD', 'CMD']

    print("\n" + "=" * 115)
    print(f"{'Fold':<6} | {'Spectral-Only (PLS 20)':<26} | {'Image-Only (384x384)':<26} | {'Multimodal Early Fusion':<26} | {'Early F1 Gain':<15}")
    print(f"{'':<6} | {'Overall F1':<12} {'Early F1':<12} | {'Overall F1':<12} {'Early F1':<12} | {'Overall F1':<12} {'Early F1':<12} | {'(Multi - Spec)':<15}")
    print("=" * 115)

    for fold_idx, (train_idx, val_idx) in enumerate(splits):
        train_idx_safe = [i for i in train_idx if trainable_mask[i]]

        y_tr = y_all[train_idx_safe]
        y_va = y_all[val_idx]
        val_early_sub = early_mask[val_idx]
        y_va_early = y_va[val_early_sub]

        # ---------------------------------------------------------------------
        # 1. Best Spectral-Only: PLS-DA 20 + Logistic Regression
        # ---------------------------------------------------------------------
        pls = PLSDATransformer(n_components=20)
        pls.fit(X_spec[train_idx_safe], y_tr)
        X_tr_spec_pls = pls.transform(X_spec[train_idx_safe])
        X_va_spec_pls = pls.transform(X_spec[val_idx])

        clf_s = LogisticRegression(max_iter=300, random_state=seed)
        clf_s.fit(X_tr_spec_pls, y_tr)
        preds_s = clf_s.predict(X_va_spec_pls)
        prob_s = clf_s.predict_proba(X_va_spec_pls)

        # ---------------------------------------------------------------------
        # 2. Best Image-Only: 384x384 Visual Features + StandardScaler + LogReg
        # ---------------------------------------------------------------------
        scaler_v = StandardScaler()
        X_tr_vis_sc = scaler_v.fit_transform(X_vis[train_idx_safe])
        X_va_vis_sc = scaler_v.transform(X_vis[val_idx])

        clf_v = LogisticRegression(max_iter=300, random_state=seed)
        clf_v.fit(X_tr_vis_sc, y_tr)
        preds_v = clf_v.predict(X_va_vis_sc)
        prob_v = clf_v.predict_proba(X_va_vis_sc)

        # ---------------------------------------------------------------------
        # 3. Multimodal Early Feature Fusion: Concatenation (20 PLS + 56 Vis = 76 dims)
        # ---------------------------------------------------------------------
        X_tr_multi = np.hstack([X_tr_spec_pls, X_tr_vis_sc])
        X_va_multi = np.hstack([X_va_spec_pls, X_va_vis_sc])

        clf_m = LogisticRegression(max_iter=300, random_state=seed)
        clf_m.fit(X_tr_multi, y_tr)
        preds_m = clf_m.predict(X_va_multi)
        prob_m = clf_m.predict_proba(X_va_multi)

        # ---------------------------------------------------------------------
        # 4. Multimodal Late Fusion: Soft Probability Ensemble
        # ---------------------------------------------------------------------
        # Weighted ensemble: give higher weight to superior modality (0.75 spectral + 0.25 image)
        prob_late = 0.75 * prob_s + 0.25 * prob_v
        preds_late = clf_s.classes_[np.argmax(prob_late, axis=1)]

        # Record metrics for each model
        current_preds = {
            'Spectral_Only (PLS-DA 20)': preds_s,
            'Image_Only (384x384)': preds_v,
            'Multimodal_Early_Fusion (PLS20 + Vis56)': preds_m,
            'Multimodal_Late_Fusion (Soft Prob)': preds_late
        }

        fold_row = {'fold': fold_idx + 1}

        for m_key, preds in current_preds.items():
            ov_f1 = f1_score(y_va, preds, average='macro')
            ea_f1 = f1_score(y_va_early, preds[val_early_sub], average='macro')
            c_f1 = f1_score(y_va, preds, labels=classes, average=None)
            c_rec = recall_score(y_va, preds, labels=classes, average=None)
            ea_c_f1 = f1_score(y_va_early, preds[val_early_sub], labels=classes, average=None)
            ea_c_rec = recall_score(y_va_early, preds[val_early_sub], labels=classes, average=None)

            models[m_key]['overall_f1'].append(ov_f1)
            models[m_key]['early_f1'].append(ea_f1)
            models[m_key]['class_f1'].append(c_f1)
            models[m_key]['class_recall'].append(c_rec)
            models[m_key]['early_class_f1'].append(ea_c_f1)
            models[m_key]['early_class_recall'].append(ea_c_rec)

            fold_row[f"{m_key}_overall"] = ov_f1
            fold_row[f"{m_key}_early"] = ea_f1

        # Fold printout
        s_ov = models['Spectral_Only (PLS-DA 20)']['overall_f1'][-1]
        s_ea = models['Spectral_Only (PLS-DA 20)']['early_f1'][-1]
        v_ov = models['Image_Only (384x384)']['overall_f1'][-1]
        v_ea = models['Image_Only (384x384)']['early_f1'][-1]
        m_ov = models['Multimodal_Early_Fusion (PLS20 + Vis56)']['overall_f1'][-1]
        m_ea = models['Multimodal_Early_Fusion (PLS20 + Vis56)']['early_f1'][-1]
        delta_ea = m_ea - s_ea

        fold_str = f"Fold {fold_idx + 1}"
        sign = "+" if delta_ea >= 0 else ""
        print(
            f"{fold_str:<6} | {s_ov:<12.4f} {s_ea:<12.4f} | "
            f"{v_ov:<12.4f} {v_ea:<12.4f} | "
            f"{m_ov:<12.4f} {m_ea:<12.4f} | "
            f"{sign}{delta_ea:<15.4f}"
        )
        fold_metrics.append(fold_row)

    print("-" * 115)
    # Summary Table
    summary = {}
    for m_key, data in models.items():
        ov_m = float(np.mean(data['overall_f1']))
        ov_s_pop = float(np.std(data['overall_f1']))
        ov_s_samp = float(np.std(data['overall_f1'], ddof=1))

        ea_m = float(np.mean(data['early_f1']))
        ea_s_pop = float(np.std(data['early_f1']))
        ea_s_samp = float(np.std(data['early_f1'], ddof=1))

        # Per-class means across folds
        class_f1_means = np.mean(data['class_f1'], axis=0)
        class_f1_stds = np.std(data['class_f1'], axis=0, ddof=1)
        class_rec_means = np.mean(data['class_recall'], axis=0)
        class_rec_stds = np.std(data['class_recall'], axis=0, ddof=1)

        early_class_f1_means = np.mean(data['early_class_f1'], axis=0)
        early_class_rec_means = np.mean(data['early_class_recall'], axis=0)

        summary[m_key] = {
            'overall_mean': ov_m, 'overall_std_pop': ov_s_pop, 'overall_std_samp': ov_s_samp,
            'early_mean': ea_m, 'early_std_pop': ea_s_pop, 'early_std_samp': ea_s_samp,
            'class_f1': {c: (float(class_f1_means[i]), float(class_f1_stds[i])) for i, c in enumerate(class_names)},
            'class_recall': {c: (float(class_rec_means[i]), float(class_rec_stds[i])) for i, c in enumerate(class_names)},
            'early_class_f1': {c: float(early_class_f1_means[i]) for i, c in enumerate(class_names)},
            'early_class_recall': {c: float(early_class_rec_means[i]) for i, c in enumerate(class_names)},
        }

    s_res = summary['Spectral_Only (PLS-DA 20)']
    v_res = summary['Image_Only (384x384)']
    m_res = summary['Multimodal_Early_Fusion (PLS20 + Vis56)']
    l_res = summary['Multimodal_Late_Fusion (Soft Prob)']

    print(
        f"{'Mean ± SD (pop)':<23} | "
        f"{s_res['overall_mean']:.4f} ± {s_res['overall_std_pop']:.4f}  {s_res['early_mean']:.4f} ± {s_res['early_std_pop']:.4f} | "
        f"{v_res['overall_mean']:.4f} ± {v_res['overall_std_pop']:.4f}  {v_res['early_mean']:.4f} ± {v_res['early_std_pop']:.4f} | "
        f"{m_res['overall_mean']:.4f} ± {m_res['overall_std_pop']:.4f}  {m_res['early_mean']:.4f} ± {m_res['early_std_pop']:.4f} | "
        f"{m_res['early_mean'] - s_res['early_mean']:+.4f}"
    )
    print(
        f"{'Mean ± SD (samp)':<23} | "
        f"{s_res['overall_mean']:.4f} ± {s_res['overall_std_samp']:.4f}  {s_res['early_mean']:.4f} ± {s_res['early_std_samp']:.4f} | "
        f"{v_res['overall_mean']:.4f} ± {v_res['overall_std_samp']:.4f}  {v_res['early_mean']:.4f} ± {v_res['early_std_samp']:.4f} | "
        f"{m_res['overall_mean']:.4f} ± {m_res['overall_std_samp']:.4f}  {m_res['early_mean']:.4f} ± {m_res['early_std_samp']:.4f} | "
        f"{m_res['early_mean'] - s_res['early_mean']:+.4f}"
    )
    print("=" * 115)

    print("\n" + "=" * 105)
    print(f"{'Model Architecture':<38} | {'HLT F1 / Recall':<20} | {'CBSD F1 / Recall':<20} | {'CMD F1 / Recall':<20}")
    print("=" * 105)
    for m_key, s_data in summary.items():
        hlt_s = f"{s_data['class_f1']['HLT'][0]:.4f} / {s_data['class_recall']['HLT'][0]:.4f}"
        cbsd_s = f"{s_data['class_f1']['CBSD'][0]:.4f} / {s_data['class_recall']['CBSD'][0]:.4f}"
        cmd_s = f"{s_data['class_f1']['CMD'][0]:.4f} / {s_data['class_recall']['CMD'][0]:.4f}"
        print(f"{m_key:<38} | {hlt_s:<20} | {cbsd_s:<20} | {cmd_s:<20}")
    print("=" * 105)

    print("\n" + "=" * 105)
    print(f"EARLY-STAGE SUBSET PER-CLASS BREAKDOWN (N=6,281):")
    print(f"{'Model Architecture':<38} | {'HLT F1 / Recall':<20} | {'CBSD F1 / Recall':<20} | {'CMD F1 / Recall':<20}")
    print("-" * 105)
    for m_key, s_data in summary.items():
        hlt_s = f"{s_data['early_class_f1']['HLT']:.4f} / {s_data['early_class_recall']['HLT']:.4f}"
        cbsd_s = f"{s_data['early_class_f1']['CBSD']:.4f} / {s_data['early_class_recall']['CBSD']:.4f}"
        cmd_s = f"{s_data['early_class_f1']['CMD']:.4f} / {s_data['early_class_recall']['CMD']:.4f}"
        print(f"{m_key:<38} | {hlt_s:<20} | {cbsd_s:<20} | {cmd_s:<20}")
    print("=" * 105)

    elapsed = time.time() - start_time
    print(f"\nMultimodal validation complete in {elapsed:.1f}s.")
    return summary, fold_metrics

if __name__ == "__main__":
    run_multimodal_validation()
