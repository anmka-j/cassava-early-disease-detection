"""
scripts/predict_cassava.py

Inference and Demonstration Script for Cassava Early Disease Detection
using the locked Tier-1 Multimodal (Spectral + Bio-Visual) Logistic Regression Pipeline.

Pipeline Architecture:
1. Blue Spectrum (3,648 channels): Independent per-sample SNV (row-wise, ddof=0).
2. Green Spectrum (3,648 channels): Independent per-sample SNV (row-wise, ddof=0).
3. Spectral Concatenation: 3,648 (B) + 3,648 (G) = 7,296 spectral features.
4. Fold-fitted PLS-DA (20 components, scale=True): 7,296 -> 20 spectral features.
5. Leaf Image: Aspect-preserving letterbox to 384x384 -> 56 handcrafted visual descriptors.
6. Fold-fitted StandardScaler: Standardizes the 56 image features.
7. Multimodal Early Fusion: 20 spectral + 56 visual = 76 fused continuous features.
8. Fold-fitted Multinomial Logistic Regression (max_iter=300, random_state=42, C=1.0, L2, L-BFGS).
9. Output: Predicted disease class (HLT, CBSD, CMD) and probability distribution.

Usage:
    # Run default demonstration (uses SAMPLE_ROW_INDEX below)
    python scripts/predict_cassava.py

    # Run with custom row index
    python scripts/predict_cassava.py --sample-index 4
    python scripts/predict_cassava.py --sample-index 897
    python scripts/predict_cassava.py --sample-index 774

    # Run with image path override
    python scripts/predict_cassava.py --sample-index 4 --image-path "path/to/image.jpg"

    # Run manual mode with user-supplied spectra and leaf image
    python scripts/predict_cassava.py --mode manual --blue-csv path/to/b.csv --green-csv path/to/g.csv --image-path path/to/image.jpg
"""

import os
import sys
import csv
import yaml
import pickle
import argparse
from pathlib import Path
from typing import Tuple, Dict, Any, Optional, List, Union

import numpy as np
import pandas as pd

# Setup repository root path
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.preprocessing.preprocess import snv, letterbox_image
from src.features.extract_features import extract_visual_descriptors


# ==============================================================================
# CONFIGURATION - EDIT THESE VALUES TO QUICKLY TEST DIFFERENT OBSERVATIONS
# ==============================================================================

# Execution mode: "dataset" (existing observation) or "manual" (custom inputs)
MODE = "dataset"

# For "dataset" mode: Row index of observation (0 to 7684).
# Example notable rows from Validation Fold 1:
#   Row 4:   HLT  (Healthy leaf)
#   Row 897: CBSD (Cassava Brown Streak Disease)
#   Row 774: CMD  (Cassava Mosaic Disease)
SAMPLE_ROW_INDEX = 897

# Optional override for leaf image path in dataset mode.
# - If None: Uses the dataset observation's verified image path on disk.
# - If a valid path: Overrides the image used for prediction. If the image differs
#   from the biological observation's recorded image, a warning is displayed.
IMAGE_PATH: Optional[str] = None

# For "manual" mode: File paths to custom spectra and image (or None to prompt in terminal)
MANUAL_BLUE_CSV: Optional[str] = None
MANUAL_GREEN_CSV: Optional[str] = None
MANUAL_IMAGE_PATH: Optional[str] = None
DEFAULT_MANUAL_FOLD = 1  # Which fold's trained artifacts to use for manual prediction (1 to 5)

# Expected channel lengths
EXPECTED_SPECTRAL_CHANNELS = 3648
EXPECTED_SPECTRAL_FUSED = 7296
EXPECTED_PLS_COMPONENTS = 20
EXPECTED_IMAGE_FEATURES = 56
EXPECTED_FUSED_DIMENSIONS = 76

# Disease Class Mapping
CLASS_MAP = {
    1: "HLT",
    2: "CBSD",
    3: "CMD",
}
CLASS_DESCRIPTIONS = {
    "HLT": "Healthy Cassava Leaf",
    "CBSD": "Cassava Brown Streak Disease",
    "CMD": "Cassava Mosaic Disease",
}


# ==============================================================================
# PATH RESOLUTION HELPERS
# ==============================================================================

def get_processed_dir() -> Path:
    """Return the processed directory path containing fold models and metadata."""
    p_repo = REPO_ROOT / "processed"
    p_data = REPO_ROOT / "data" / "processed"
    if p_data.exists() and (p_data / "cohort_metadata.csv").exists():
        return p_data
    if p_repo.exists() and (p_repo / "cohort_metadata.csv").exists():
        return p_repo
    raise FileNotFoundError("Could not find processed artifacts in 'data/processed/' or 'processed/'.")


def get_model_dir() -> Path:
    """Return model directory containing fold models (checks linear_regression/models first)."""
    local_models = REPO_ROOT / "linear_regression" / "models"
    if (local_models / "fold_1" / "model.pkl").exists():
        return local_models
    return get_processed_dir()


def get_results_dir() -> Path:
    """Return results directory containing oof_predictions.csv."""
    local_results = REPO_ROOT / "linear_regression" / "results" / "metrics"
    if (local_results / "oof_predictions.csv").exists():
        return local_results
    return get_processed_dir() / "final_results"


def get_raw_dir() -> Path:
    """Resolve the directory containing raw CSV files and leaf images."""
    config_file = REPO_ROOT / "configs" / "config.yaml"
    if config_file.exists():
        try:
            with open(config_file, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f)
                raw_cfg = cfg.get("data", {}).get("raw_dir")
                if raw_cfg and Path(raw_cfg).exists():
                    return Path(raw_cfg)
        except Exception:
            pass

    # Default fallback
    candidate = Path("D:/Cassava Research/Cassava_Cleaned")
    if candidate.exists():
        return candidate

    candidate_local = REPO_ROOT / "data" / "raw"
    if candidate_local.exists() and (candidate_local / "combined_Reading_b_FINAL.csv").exists():
        return candidate_local

    raise FileNotFoundError(
        f"Raw data directory not found. Checked 'configs/config.yaml' and '{candidate}'. "
        "Please ensure the raw dataset path is correctly configured."
    )


# ==============================================================================
# DATA LOADING & VALIDATION
# ==============================================================================

def load_dataset_metadata(processed_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load cohort metadata and fold assignments."""
    cohort_path = processed_dir / "cohort_metadata.csv"
    folds_path = processed_dir / "fold_assignments.csv"

    if not cohort_path.exists():
        raise FileNotFoundError(f"Missing cohort metadata: {cohort_path}")
    if not folds_path.exists():
        raise FileNotFoundError(f"Missing fold assignments: {folds_path}")

    df_cohort = pd.read_csv(cohort_path)
    df_folds = pd.read_csv(folds_path)
    return df_cohort, df_folds


def load_dataset_observation_spectra(
    row_index: int,
    raw_dir: Path,
    df_cohort: pd.DataFrame
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Extract Blue and Green raw spectra for a specific observation directly from CSV files.

    Preserves verified project alignment rules:
    - B CSV rows align 1-to-1 with cohort rows.
    - Biological join key matches across B and G channels.
    - Spectral columns (indices 5-3652) are extracted without zero-imputation.
    - Metadata columns (class, expert_score, chemical_test, etc.) are strictly excluded.
    """
    b_csv_path = raw_dir / "combined_Reading_b_FINAL.csv"
    g_csv_path = raw_dir / "combined_Reading_g_FINAL.csv"

    if not b_csv_path.exists():
        raise FileNotFoundError(f"Blue channel CSV not found: {b_csv_path}")
    if not g_csv_path.exists():
        raise FileNotFoundError(f"Green channel CSV not found: {g_csv_path}")

    target_obs = df_cohort.iloc[row_index]
    target_join_key = str(target_obs["join_key"])

    # 1. Read Blue spectrum from b_csv_path at row_index
    with open(b_csv_path, "r", encoding="utf-8", newline="") as fb:
        reader_b = csv.reader(fb)
        header_b = next(reader_b)
        for _ in range(row_index):
            next(reader_b)
        row_b = next(reader_b)

    dict_b = dict(zip(header_b, row_b))
    name_b = dict_b["image_name"]
    src_b = dict_b["source_experiment"]
    key_b = name_b[:-1] if src_b == "field" else name_b
    if key_b != target_join_key:
        raise ValueError(
            f"Join key mismatch at row {row_index}: B CSV key '{key_b}' != cohort key '{target_join_key}'"
        )

    wave_cols_b = [c for c in header_b if c.replace(".", "").lstrip("-").isdigit()]
    if len(wave_cols_b) != EXPECTED_SPECTRAL_CHANNELS:
        raise ValueError(f"Expected {EXPECTED_SPECTRAL_CHANNELS} Blue channels, found {len(wave_cols_b)}")

    spec_b = np.array([float(dict_b[c]) for c in wave_cols_b], dtype=np.float64)

    # 2. Read matching Green spectrum from g_csv_path
    with open(g_csv_path, "r", encoding="utf-8", newline="") as fg:
        reader_g = csv.reader(fg)
        header_g = next(reader_g)
        img_idx_g = header_g.index("image_name")
        src_idx_g = header_g.index("source_experiment")
        wave_indices_g = [i for i, c in enumerate(header_g) if c.replace(".", "").lstrip("-").isdigit()]

        if len(wave_indices_g) != EXPECTED_SPECTRAL_CHANNELS:
            raise ValueError(f"Expected {EXPECTED_SPECTRAL_CHANNELS} Green channels, found {len(wave_indices_g)}")

        row_g = None
        for r in reader_g:
            g_name = r[img_idx_g]
            g_src = r[src_idx_g]
            g_key = g_name[:-1] if g_src == "field" else g_name
            if g_key == target_join_key:
                row_g = r
                break

    if row_g is None:
        raise ValueError(f"Could not find matching Green spectrum for join key '{target_join_key}'")

    spec_g = np.array([float(row_g[i]) for i in wave_indices_g], dtype=np.float64)

    metadata = {
        "row_index": row_index,
        "join_key": target_join_key,
        "image_name": str(target_obs["image_name"]),
        "source_experiment": str(target_obs["source_experiment"]),
        "plant_group": str(target_obs["plant_group"]),
        "resolved_image_path": str(target_obs["resolved_image_path"]),
        "class_true": int(target_obs["class"]),
        "is_trainable": bool(target_obs["is_trainable"]),
    }

    return spec_b, spec_g, metadata


def validate_spectral_array(arr: np.ndarray, channel_name: str) -> np.ndarray:
    """Validate that a spectrum has exactly 3,648 finite numeric values with non-zero variance."""
    if arr.ndim != 1:
        arr = arr.flatten()

    if len(arr) != EXPECTED_SPECTRAL_CHANNELS:
        raise ValueError(
            f"Invalid {channel_name} spectrum length: got {len(arr)} values, but exactly "
            f"{EXPECTED_SPECTRAL_CHANNELS} values are required. Silent truncation or padding is not allowed."
        )

    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{channel_name} spectrum contains NaN or infinite values. All readings must be finite numbers.")

    variance = np.var(arr)
    if variance == 0 or np.isnan(variance):
        raise ValueError(
            f"{channel_name} spectrum has zero variance (all values are identical). "
            "Standard Normal Variate (SNV) normalization requires non-zero standard deviation."
        )

    return arr.astype(np.float64)


def parse_spectrum_from_input(source: Union[str, Path], channel_name: str) -> np.ndarray:
    """Parse a 3,648-element numeric spectrum from either a CSV file path or a comma-separated string."""
    source_str = str(source).strip()

    # Check if source is an existing file path
    p = Path(source_str)
    if p.exists() and p.is_file():
        text = p.read_text(encoding="utf-8").strip()
    else:
        text = source_str

    # Parse comma-separated or whitespace-separated tokens
    raw_tokens = [tok.strip() for tok in text.replace("\n", ",").replace(";", ",").split(",") if tok.strip()]

    # If first token is a header name, discard non-numeric tokens
    numeric_values: List[float] = []
    for tok in raw_tokens:
        try:
            numeric_values.append(float(tok))
        except ValueError:
            # Skip header labels if present
            continue

    arr = np.array(numeric_values, dtype=np.float64)
    return validate_spectral_array(arr, channel_name)


# ==============================================================================
# ARTIFACT LOADING & PIPELINE EXECUTION
# ==============================================================================

def load_fold_models(
    fold_num: int,
    model_dir: Optional[Path] = None,
    processed_dir: Optional[Path] = None
) -> Tuple[Any, Any, Any]:
    """Load matching fold-fitted PLS-DA model, image StandardScaler, and Logistic Regression classifier."""
    dir_to_use = model_dir or processed_dir or get_model_dir()
    fold_dir = dir_to_use / f"fold_{fold_num}"
    if (fold_dir / "model.pkl").exists():
        pls_path = fold_dir / "pls_model.pkl"
        scaler_path = fold_dir / "scaler.pkl"
        model_path = fold_dir / "model.pkl"
    else:
        pls_path = dir_to_use / f"pls_da/fold_{fold_num}/pls_model.pkl"
        scaler_path = dir_to_use / f"image_features/fold_{fold_num}/scaler.pkl"
        model_path = dir_to_use / f"multimodal/fold_{fold_num}/model.pkl"

    for path, desc in [
        (pls_path, f"Fold {fold_num} PLS-DA model"),
        (scaler_path, f"Fold {fold_num} Image StandardScaler"),
        (model_path, f"Fold {fold_num} Logistic Regression classifier"),
    ]:
        if not path.exists():
            raise FileNotFoundError(
                f"Required model artifact missing: {desc} at '{path}'. "
                "Do not substitute a different fold or silently train a replacement."
            )

    with open(pls_path, "rb") as f:
        pls_model = pickle.load(f)
    with open(scaler_path, "rb") as f:
        image_scaler = pickle.load(f)
    with open(model_path, "rb") as f:
        lr_model = pickle.load(f)

    # Dimensionality and compatibility verification
    if getattr(pls_model, "n_components", None) != EXPECTED_PLS_COMPONENTS:
        raise ValueError(
            f"Loaded PLS-DA model has {getattr(pls_model, 'n_components', None)} components; expected {EXPECTED_PLS_COMPONENTS}."
        )

    if not hasattr(image_scaler, "mean_") or len(image_scaler.mean_) != EXPECTED_IMAGE_FEATURES:
        raise ValueError(
            f"Loaded Image StandardScaler has input dimension {len(getattr(image_scaler, 'mean_', []))}; expected {EXPECTED_IMAGE_FEATURES}."
        )

    if not hasattr(lr_model, "classes_") or not np.array_equal(lr_model.classes_, [1, 2, 3]):
        raise ValueError(
            f"Loaded Logistic Regression model has classes {getattr(lr_model, 'classes_', None)}; expected [1, 2, 3]."
        )

    if lr_model.coef_.shape[1] != EXPECTED_FUSED_DIMENSIONS:
        raise ValueError(
            f"Loaded Logistic Regression model expects {lr_model.coef_.shape[1]} features; expected {EXPECTED_FUSED_DIMENSIONS}."
        )

    return pls_model, image_scaler, lr_model


def run_pipeline_inference(
    spec_b: np.ndarray,
    spec_g: np.ndarray,
    image_path: Union[str, Path],
    pls_model: Any,
    image_scaler: Any,
    lr_model: Any,
) -> Dict[str, Any]:
    """Execute the locked Tier-1 inference pipeline on validated inputs.

    Steps:
    1. Independent per-sample SNV on Blue (3,648) and Green (3,648).
    2. Concatenation -> 7,296 spectral vector.
    3. PLS-DA transform -> 20 spectral latent features.
    4. Image aspect-preserving letterbox to 384x384 -> 56 handcrafted visual descriptors.
    5. StandardScaler transform -> 56 standardized visual features.
    6. Multimodal Early Fusion -> 76 fused continuous features.
    7. Multinomial Logistic Regression -> class prediction and probability distribution.
    """
    # 0. Validate image path exists on disk
    img_p = Path(image_path)
    if not img_p.exists():
        raise FileNotFoundError(f"Leaf image not found on disk: {img_p}")

    # 1. Validate spectral arrays
    spec_b = validate_spectral_array(spec_b, "Blue")
    spec_g = validate_spectral_array(spec_g, "Green")

    # 2. Independent per-sample SNV (ddof=0 formula locked in project)
    b_snv = snv(spec_b.reshape(1, -1), ddof=0)
    g_snv = snv(spec_g.reshape(1, -1), ddof=0)
    spectral_bg = np.hstack([b_snv, g_snv]).astype(np.float32)

    assert spectral_bg.shape == (1, EXPECTED_SPECTRAL_FUSED), (
        f"Unexpected spectral concatenation shape: {spectral_bg.shape}"
    )

    # 3. Supervised PLS-DA projection (7,296 -> 20)
    spectral_features_20 = pls_model.transform(spectral_bg).astype(np.float32)
    assert spectral_features_20.shape == (1, EXPECTED_PLS_COMPONENTS), (
        f"Unexpected PLS features shape: {spectral_features_20.shape}"
    )

    # 4. Leaf Image: Letterbox to 384x384 and extract 56 visual descriptors
    img_p = Path(image_path)
    if not img_p.exists():
        raise FileNotFoundError(f"Leaf image not found on disk: {img_p}")

    letterboxed_rgb = letterbox_image(str(img_p), target_size=(384, 384))
    raw_visual_56 = extract_visual_descriptors(letterboxed_rgb).reshape(1, -1)

    if raw_visual_56.shape != (1, EXPECTED_IMAGE_FEATURES):
        raise ValueError(f"Extracted image features shape {raw_visual_56.shape} != (1, {EXPECTED_IMAGE_FEATURES})")

    if not np.all(np.isfinite(raw_visual_56)):
        raise ValueError("Extracted image feature vector contains NaN or infinite values.")

    # 5. Image standardization using fold-fitted StandardScaler
    standardized_visual_56 = image_scaler.transform(raw_visual_56).astype(np.float32)

    # 6. Early Multimodal Feature Fusion: 20 + 56 = 76
    fused_features_76 = np.hstack([spectral_features_20, standardized_visual_56]).astype(np.float32)
    assert fused_features_76.shape == (1, EXPECTED_FUSED_DIMENSIONS), (
        f"Fused feature dimension {fused_features_76.shape} != (1, {EXPECTED_FUSED_DIMENSIONS})"
    )

    if not np.all(np.isfinite(fused_features_76)):
        raise ValueError("Fused multimodal feature vector contains NaN or infinite values.")

    # 7. Multinomial Logistic Regression Prediction
    pred_class_id = int(lr_model.predict(fused_features_76)[0])
    pred_probs = lr_model.predict_proba(fused_features_76)[0].astype(np.float64)

    # Probability integrity checks
    prob_sum = float(np.sum(pred_probs))
    if not np.isclose(prob_sum, 1.0, atol=1e-5):
        raise ValueError(f"Class probabilities do not sum to 1.0 (sum = {prob_sum:.6f})")

    if np.any(pred_probs < 0.0) or np.any(pred_probs > 1.0):
        raise ValueError(f"Class probabilities outside [0, 1] range: {pred_probs}")

    argmax_class = int(lr_model.classes_[np.argmax(pred_probs)])
    if argmax_class != pred_class_id:
        raise ValueError(
            f"Prediction mismatch: argmax class {argmax_class} does not match model.predict {pred_class_id}"
        )

    prob_dict = {
        "HLT": float(pred_probs[0]),
        "CBSD": float(pred_probs[1]),
        "CMD": float(pred_probs[2]),
    }

    return {
        "predicted_class_id": pred_class_id,
        "predicted_class_name": CLASS_MAP[pred_class_id],
        "class_probabilities": prob_dict,
        "probabilities_array": pred_probs,
        "fused_features": fused_features_76[0],
        "spectral_features_20": spectral_features_20[0],
        "visual_features_56": standardized_visual_56[0],
    }


# ==============================================================================
# DISPLAY & OUTPUT FORMATTING
# ==============================================================================

def display_prediction_results(
    result: Dict[str, Any],
    sample_info: Optional[Dict[str, Any]] = None,
    validation_match: Optional[Dict[str, Any]] = None,
    image_warning: Optional[str] = None
):
    """Format and print prediction output matching required terminal layout."""
    pred_class = result["predicted_class_name"]
    probs = result["class_probabilities"]

    print("\n" + "=" * 60)
    print("Cassava Disease Prediction")
    print("-" * 60)
    print(f"Predicted class: {pred_class} ({CLASS_DESCRIPTIONS.get(pred_class, pred_class)})")
    print()
    print("Class probabilities:")
    print(f"HLT:  {probs['HLT'] * 100:6.2f}%")
    print(f"CBSD: {probs['CBSD'] * 100:6.2f}%")
    print(f"CMD:  {probs['CMD'] * 100:6.2f}%")
    print()
    print("Note: Probabilities are statistical model estimates, not guaranteed diagnostic certainty.")
    print("=" * 60)

    # Print observation provenance if available
    if sample_info:
        print("\nObservation Provenance & Validation Details:")
        print(f"  Sample Row Index   : {sample_info.get('row_index', 'N/A')}")
        print(f"  Image / Join Key   : {sample_info.get('image_name', 'N/A')} ({sample_info.get('join_key', 'N/A')})")
        print(f"  Source Environment : {sample_info.get('source_experiment', 'N/A')}")
        print(f"  Macro Plant Group  : {sample_info.get('plant_group', 'N/A')}")
        print(f"  Assigned Val Fold  : Fold {sample_info.get('fold_num', 'N/A')} (sample was strictly held out during model fitting)")
        print(f"  Ground-Truth Class : {CLASS_MAP.get(sample_info.get('class_true'), 'N/A')} (Class {sample_info.get('class_true')})")
        if not sample_info.get("is_trainable", True):
            print("  Audit Note         : Observation is marked inconclusive in dataset audit (excluded from training loss).")

    # Print image warning if an overridden or mismatched image was used
    if image_warning:
        print("\n" + "!" * 60)
        print("INPUT ALIGNMENT WARNING:")
        print(f"  {image_warning}")
        print("!" * 60)

    # Print verification against saved out-of-fold benchmark result
    if validation_match:
        print("\nFrozen Out-Of-Fold Benchmark Verification:")
        saved_pred = validation_match["saved_pred_name"]
        match_pred = validation_match["pred_matches"]
        max_diff = validation_match["max_prob_diff"]
        status = "MATCH (PASS)" if match_pred and max_diff < 1e-4 else "DISCREPANCY (FAIL)"

        print(f"  Saved Benchmark Prediction  : {saved_pred}")
        print(f"  Predicted vs Saved Match    : {'YES' if match_pred else 'NO'}")
        print(f"  Max Absolute Prob Difference: {max_diff:.2e} (float32 storage vs float64 tolerance)")
        print(f"  Independent Recheck Verdict : {status}")

    print()


# ==============================================================================
# MAIN PROGRAM LOGIC
# ==============================================================================

def run_dataset_mode(
    sample_index: int,
    image_override: Optional[str] = None,
    interactive_image: bool = False
):
    """Execute prediction on an existing observation from the verified dataset."""
    processed_dir = get_processed_dir()
    raw_dir = get_raw_dir()

    # Load dataset metadata
    df_cohort, df_folds = load_dataset_metadata(processed_dir)

    if sample_index < 0 or sample_index >= len(df_cohort):
        raise ValueError(
            f"Invalid SAMPLE_ROW_INDEX={sample_index}. Dataset contains {len(df_cohort)} rows (indices 0 to {len(df_cohort) - 1})."
        )

    # Determine fold assignment for this observation
    # In fold_assignments.csv, 'fold' is 0-indexed (0 to 4), corresponding to Fold 1 to 5
    fold_0indexed = int(df_folds.loc[df_folds["row_index"] == sample_index, "fold"].iloc[0])
    fold_num = fold_0indexed + 1

    print("\n" + "#" * 60)
    print("Cassava Early Disease Detection - Tier-1 Multimodal Demo")
    print(f"Mode: Dataset Demonstration | Observation Row: {sample_index}")
    print(f"Selected Validation Fold: Fold {fold_num} (100% held out from training)")
    print("#" * 60)

    # Load raw B and G spectra from original CSV files
    print("\n[1/4] Loading original B & G spectra from dataset CSV files...")
    spec_b, spec_g, obs_meta = load_dataset_observation_spectra(sample_index, raw_dir, df_cohort)
    obs_meta["fold_num"] = fold_num
    print(f"      Loaded 3,648 Blue channels and 3,648 Green channels for '{obs_meta['image_name']}'.")

    # Determine image path
    recorded_image_path = obs_meta["resolved_image_path"]
    chosen_image_path = recorded_image_path
    image_warning = None

    if interactive_image:
        print(f"\nCurrent recorded leaf image path:\n  {recorded_image_path}")
        user_input = input("Press ENTER to keep recorded image, or paste a new image path: ").strip()
        if user_input:
            chosen_image_path = user_input

    elif image_override:
        chosen_image_path = image_override

    # Verify chosen image exists
    chosen_p = Path(chosen_image_path)
    if not chosen_p.exists():
        raise FileNotFoundError(f"Selected leaf image does not exist: {chosen_image_path}")

    # Check image alignment against observation
    try:
        is_same_file = chosen_p.resolve() == Path(recorded_image_path).resolve()
    except Exception:
        is_same_file = chosen_p.name == Path(recorded_image_path).name

    if not is_same_file:
        image_warning = (
            f"The image path provided ('{chosen_p.name}') differs from the observation's "
            f"recorded image ('{Path(recorded_image_path).name}').\n  "
            "Warning: Blue spectrum, Green spectrum, and image may not represent the same physical leaf!"
        )

    print("\n[2/4] Loading matching Fold %d model artifacts (PLS-DA, Image Scaler, Logistic Regression)..." % fold_num)
    model_dir = get_model_dir()
    pls_model, image_scaler, lr_model = load_fold_models(fold_num, model_dir)
    print("      Model artifacts verified and loaded successfully.")

    print("\n[3/4] Executing preprocessing, feature extraction, early fusion, and classification...")
    prediction_result = run_pipeline_inference(
        spec_b=spec_b,
        spec_g=spec_g,
        image_path=chosen_image_path,
        pls_model=pls_model,
        image_scaler=image_scaler,
        lr_model=lr_model,
    )

    # Verification against saved out-of-fold benchmark
    validation_match = None
    results_dir = get_results_dir()
    oof_csv_path = results_dir / "oof_predictions.csv"
    if oof_csv_path.exists() and is_same_file:
        try:
            df_oof = pd.read_csv(oof_csv_path)
            matching_oof = df_oof.loc[df_oof["row_index"] == sample_index]
            if not matching_oof.empty:
                saved_row = matching_oof.iloc[0]
                saved_pred_id = int(saved_row["prediction"])
                saved_probs = np.array([
                    float(saved_row["prob_HLT"]),
                    float(saved_row["prob_CBSD"]),
                    float(saved_row["prob_CMD"]),
                ], dtype=np.float64)

                max_diff = float(np.max(np.abs(prediction_result["probabilities_array"] - saved_probs)))
                validation_match = {
                    "saved_pred_id": saved_pred_id,
                    "saved_pred_name": CLASS_MAP.get(saved_pred_id, str(saved_pred_id)),
                    "saved_probs": saved_probs,
                    "pred_matches": (prediction_result["predicted_class_id"] == saved_pred_id),
                    "max_prob_diff": max_diff,
                }
        except Exception as e:
            print(f"[Notice: Could not load saved OOF comparison: {e}]")

    print("\n[4/4] Prediction Complete.")
    display_prediction_results(
        result=prediction_result,
        sample_info=obs_meta,
        validation_match=validation_match,
        image_warning=image_warning,
    )


def run_manual_mode(
    blue_source: Optional[Union[str, Path]],
    green_source: Optional[Union[str, Path]],
    image_path: Optional[Union[str, Path]],
    fold_num: int = DEFAULT_MANUAL_FOLD
):
    """Execute prediction on user-supplied spectra and leaf image."""
    processed_dir = get_processed_dir()

    print("\n" + "#" * 60)
    print("Cassava Early Disease Detection - Manual Input Mode")
    print(f"Using Frozen Fold {fold_num} Model Artifacts")
    print("#" * 60)

    # Prompt for Blue spectrum if not provided
    if not blue_source:
        print("\nPlease provide the Blue spectrum:")
        print("  - Either enter the path to a CSV file containing 3,648 numeric values,")
        print("  - OR paste 3,648 comma-separated numbers directly into the terminal.")
        blue_source = input("Blue spectrum input: ").strip()

    if not green_source:
        print("\nPlease provide the Green spectrum:")
        print("  - Either enter the path to a CSV file containing 3,648 numeric values,")
        print("  - OR paste 3,648 comma-separated numbers directly into the terminal.")
        green_source = input("Green spectrum input: ").strip()

    if not image_path:
        print("\nPlease enter the path to the corresponding leaf image:")
        image_path = input("Leaf image path: ").strip()

    if not image_path:
        raise ValueError("A corresponding leaf image is required for this multimodal model. Image alone is not sufficient.")

    print("\n[1/3] Parsing and validating spectral measurements...")
    spec_b = parse_spectrum_from_input(blue_source, "Blue")
    spec_g = parse_spectrum_from_input(green_source, "Green")
    print(f"      Blue spectrum: {len(spec_b)} valid channels.")
    print(f"      Green spectrum: {len(spec_g)} valid channels.")

    print(f"\n[2/3] Loading Fold {fold_num} model artifacts...")
    model_dir = get_model_dir()
    pls_model, image_scaler, lr_model = load_fold_models(fold_num, model_dir)

    print("\n[3/3] Running multimodal feature extraction and inference...")
    result = run_pipeline_inference(
        spec_b=spec_b,
        spec_g=spec_g,
        image_path=image_path,
        pls_model=pls_model,
        image_scaler=image_scaler,
        lr_model=lr_model,
    )

    display_prediction_results(
        result=result,
        sample_info={"fold_num": fold_num, "image_name": Path(image_path).name},
        validation_match=None,
        image_warning=None,
    )


# ==============================================================================
# CLI PARSER
# ==============================================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Cassava Early Disease Detection Multimodal Inference & Demo",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--mode",
        choices=["dataset", "manual"],
        default=MODE,
        help="Prediction mode: 'dataset' (demonstration on existing observation) or 'manual' (new inputs).",
    )
    parser.add_argument(
        "--sample-index",
        type=int,
        default=SAMPLE_ROW_INDEX,
        help="Row index of dataset observation (0 to 7684) to demonstrate. Default: %(default)s.",
    )
    parser.add_argument(
        "--image-path",
        type=str,
        default=IMAGE_PATH,
        help="Path to leaf image. In dataset mode, overrides the observation's recorded image. Required in manual mode.",
    )
    parser.add_argument(
        "--interactive-image",
        action="store_true",
        help="Prompt in the terminal to view or edit the image path at runtime.",
    )
    parser.add_argument(
        "--blue-csv",
        type=str,
        default=MANUAL_BLUE_CSV,
        help="Manual mode: path to CSV file containing 3,648 Blue spectral channels.",
    )
    parser.add_argument(
        "--green-csv",
        type=str,
        default=MANUAL_GREEN_CSV,
        help="Manual mode: path to CSV file containing 3,648 Green spectral channels.",
    )
    parser.add_argument(
        "--fold",
        type=int,
        choices=[1, 2, 3, 4, 5],
        default=DEFAULT_MANUAL_FOLD,
        help="Fold model to use for manual prediction (1 to 5). Default: %(default)s.",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    try:
        if args.mode == "dataset":
            run_dataset_mode(
                sample_index=args.sample_index,
                image_override=args.image_path,
                interactive_image=args.interactive_image,
            )
        elif args.mode == "manual":
            run_manual_mode(
                blue_source=args.blue_csv,
                green_source=args.green_csv,
                image_path=args.image_path,
                fold_num=args.fold,
            )
        else:
            raise ValueError(f"Unknown mode: {args.mode}")

    except Exception as exc:
        print(f"\n[ERROR] Pipeline execution halted: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
