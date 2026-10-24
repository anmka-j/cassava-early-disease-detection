"""
tests/test_predict_cassava.py

Focused test suite for the inference and demonstration pipeline:
- Spectrum length and numerical validation (strict 3,648 channels, zero variance, NaN/Inf rejection).
- Image loading, 384x384 letterboxing, and 56 handcrafted visual descriptors.
- Model artifact compatibility and 76-dimensional multimodal early fusion.
- Class and probability ordering integrity (HLT=1, CBSD=2, CMD=3, stochasticity).
- End-to-end prediction consistency against saved frozen validation benchmarks.
- Image mismatch detection and warning behavior.
"""

import sys
import pickle
from pathlib import Path
import pytest
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from scripts.predict_cassava import (
    validate_spectral_array,
    parse_spectrum_from_input,
    load_fold_models,
    run_pipeline_inference,
    load_dataset_observation_spectra,
    get_processed_dir,
    get_raw_dir,
    EXPECTED_SPECTRAL_CHANNELS,
    EXPECTED_SPECTRAL_FUSED,
    EXPECTED_PLS_COMPONENTS,
    EXPECTED_IMAGE_FEATURES,
    EXPECTED_FUSED_DIMENSIONS,
    CLASS_MAP,
)
from src.preprocessing.preprocess import letterbox_image
from src.features.extract_features import extract_visual_descriptors


@pytest.fixture(scope="session")
def processed_dir():
    return get_processed_dir()


@pytest.fixture(scope="session")
def raw_dir():
    return get_raw_dir()


@pytest.fixture(scope="session")
def fold1_models(processed_dir):
    return load_fold_models(fold_num=1, processed_dir=processed_dir)


@pytest.fixture(scope="session")
def cohort_metadata(processed_dir):
    return pd.read_csv(processed_dir / "cohort_metadata.csv")


@pytest.fixture(scope="session")
def sample_leaf_image(cohort_metadata):
    img_path = Path(cohort_metadata.iloc[4]["resolved_image_path"])
    assert img_path.exists(), f"Sample image not found: {img_path}"
    return img_path


# ==============================================================================
# 1. SPECTRAL VALIDATION TESTS
# ==============================================================================

def test_spectral_array_valid():
    """Verify that a valid spectrum of 3,648 values passes without error."""
    valid_spec = np.linspace(100.0, 2000.0, EXPECTED_SPECTRAL_CHANNELS)
    checked = validate_spectral_array(valid_spec, "Blue")
    assert len(checked) == EXPECTED_SPECTRAL_CHANNELS
    assert checked.dtype == np.float64


def test_spectral_array_truncated_fails():
    """Verify that a truncated spectrum (3,647 values) raises ValueError."""
    truncated = np.ones(EXPECTED_SPECTRAL_CHANNELS - 1)
    with pytest.raises(ValueError, match="Invalid Blue spectrum length.*3647.*3648"):
        validate_spectral_array(truncated, "Blue")


def test_spectral_array_padded_fails():
    """Verify that an over-length spectrum (3,649 values) raises ValueError."""
    padded = np.ones(EXPECTED_SPECTRAL_CHANNELS + 1)
    with pytest.raises(ValueError, match="Invalid Green spectrum length.*3649.*3648"):
        validate_spectral_array(padded, "Green")


def test_spectral_array_nan_inf_fails():
    """Verify that non-finite values (NaN or Inf) are rejected."""
    spec_nan = np.ones(EXPECTED_SPECTRAL_CHANNELS)
    spec_nan[100] = np.nan
    with pytest.raises(ValueError, match="contains NaN or infinite"):
        validate_spectral_array(spec_nan, "Blue")

    spec_inf = np.ones(EXPECTED_SPECTRAL_CHANNELS)
    spec_inf[200] = np.inf
    with pytest.raises(ValueError, match="contains NaN or infinite"):
        validate_spectral_array(spec_inf, "Green")


def test_spectral_array_zero_variance_fails():
    """Verify that constant spectrum with zero variance is rejected (SNV requirement)."""
    constant_spec = np.full(EXPECTED_SPECTRAL_CHANNELS, 500.0)
    with pytest.raises(ValueError, match="zero variance"):
        validate_spectral_array(constant_spec, "Blue")


def test_parse_spectrum_from_string(tmp_path):
    """Verify parsing spectrum from comma-separated string and temporary CSV file."""
    rng = np.random.default_rng(123)
    vals = rng.uniform(200.0, 1500.0, EXPECTED_SPECTRAL_CHANNELS)

    # String input
    str_input = ",".join(f"{v:.4f}" for v in vals)
    parsed_from_str = parse_spectrum_from_input(str_input, "Blue")
    assert len(parsed_from_str) == EXPECTED_SPECTRAL_CHANNELS
    assert np.allclose(parsed_from_str, vals, atol=1e-3)

    # CSV file input
    csv_file = tmp_path / "test_spec.csv"
    np.savetxt(csv_file, vals, delimiter=",")
    parsed_from_file = parse_spectrum_from_input(csv_file, "Green")
    assert len(parsed_from_file) == EXPECTED_SPECTRAL_CHANNELS
    assert np.allclose(parsed_from_file, vals, atol=1e-5)


# ==============================================================================
# 2. IMAGE PREPROCESSING & FEATURE EXTRACTION TESTS
# ==============================================================================

def test_image_letterbox_and_visual_features(sample_leaf_image):
    """Verify aspect-preserving letterbox yields (384, 384, 3) and exactly 56 visual features."""
    letterboxed = letterbox_image(str(sample_leaf_image), target_size=(384, 384))
    assert letterboxed.shape == (384, 384, 3)
    assert letterboxed.dtype == np.uint8

    visual_features = extract_visual_descriptors(letterboxed)
    assert visual_features.shape == (EXPECTED_IMAGE_FEATURES,)
    assert visual_features.dtype == np.float32
    assert np.all(np.isfinite(visual_features))


def test_missing_image_raises_error():
    """Verify that a non-existent image path raises FileNotFoundError."""
    missing_path = Path("non_existent_folder/missing_image_xyz.jpg")
    with pytest.raises(FileNotFoundError):
        run_pipeline_inference(
            spec_b=np.linspace(100, 2000, EXPECTED_SPECTRAL_CHANNELS),
            spec_g=np.linspace(100, 2000, EXPECTED_SPECTRAL_CHANNELS),
            image_path=missing_path,
            pls_model=None,
            image_scaler=None,
            lr_model=None,
        )


# ==============================================================================
# 3. MODEL ARTIFACTS & MULTIMODAL INFERENCE TESTS
# ==============================================================================

def test_fold1_model_artifacts_integrity(fold1_models):
    """Verify Fold 1 artifacts match exact locked dimensionalities and class definitions."""
    pls_model, image_scaler, lr_model = fold1_models

    # PLS-DA
    assert pls_model.n_components == EXPECTED_PLS_COMPONENTS

    # Image scaler
    assert image_scaler.mean_.shape == (EXPECTED_IMAGE_FEATURES,)
    assert image_scaler.scale_.shape == (EXPECTED_IMAGE_FEATURES,)

    # Logistic Regression
    assert np.array_equal(lr_model.classes_, [1, 2, 3])
    assert lr_model.coef_.shape == (3, EXPECTED_FUSED_DIMENSIONS)
    assert lr_model.intercept_.shape == (3,)


def test_multimodal_pipeline_dimensionality_and_probabilities(fold1_models, sample_leaf_image):
    """Verify 76-D fusion, probability stochasticity, and argmax alignment."""
    pls_model, image_scaler, lr_model = fold1_models

    rng = np.random.default_rng(42)
    spec_b = rng.uniform(300.0, 2000.0, EXPECTED_SPECTRAL_CHANNELS)
    spec_g = rng.uniform(300.0, 2000.0, EXPECTED_SPECTRAL_CHANNELS)

    result = run_pipeline_inference(
        spec_b=spec_b,
        spec_g=spec_g,
        image_path=sample_leaf_image,
        pls_model=pls_model,
        image_scaler=image_scaler,
        lr_model=lr_model,
    )

    # Dimensionalities
    assert len(result["spectral_features_20"]) == EXPECTED_PLS_COMPONENTS
    assert len(result["visual_features_56"]) == EXPECTED_IMAGE_FEATURES
    assert len(result["fused_features"]) == EXPECTED_FUSED_DIMENSIONS

    # Classes and Probabilities
    pred_id = result["predicted_class_id"]
    pred_name = result["predicted_class_name"]
    probs = result["probabilities_array"]

    assert pred_id in [1, 2, 3]
    assert pred_name == CLASS_MAP[pred_id]
    assert probs.shape == (3,)
    assert np.isclose(np.sum(probs), 1.0, atol=1e-5)
    assert np.all(probs >= 0.0) and np.all(probs <= 1.0)
    assert int(lr_model.classes_[np.argmax(probs)]) == pred_id


# ==============================================================================
# 4. BENCHMARK PREDICTION CONSISTENCY TESTS
# ==============================================================================

@pytest.mark.parametrize(
    "row_index, expected_class_id, expected_class_name",
    [
        (4, 1, "HLT"),     # Healthy held out sample in Fold 1
        (897, 2, "CBSD"),  # Brown streak held out sample in Fold 1
        (774, 3, "CMD"),   # Mosaic disease held out sample in Fold 1
    ]
)
def test_dataset_sample_matches_saved_validation_benchmark(
    row_index,
    expected_class_id,
    expected_class_name,
    processed_dir,
    raw_dir,
    cohort_metadata,
    fold1_models,
):
    """Verify that predictions and probabilities on existing validation samples

    match the frozen out-of-fold benchmark results saved in oof_predictions.csv
    within floating-point precision tolerance (float32 storage vs float64 computation).
    """
    pls_model, image_scaler, lr_model = fold1_models

    # Load original raw B and G spectra from CSVs
    spec_b, spec_g, meta = load_dataset_observation_spectra(row_index, raw_dir, cohort_metadata)
    img_path = Path(meta["resolved_image_path"])

    # Run inference
    result = run_pipeline_inference(
        spec_b=spec_b,
        spec_g=spec_g,
        image_path=img_path,
        pls_model=pls_model,
        image_scaler=image_scaler,
        lr_model=lr_model,
    )

    # 1. Check predicted class matches ground truth and benchmark prediction
    assert result["predicted_class_id"] == expected_class_id
    assert result["predicted_class_name"] == expected_class_name

    # 2. Check against saved OOF predictions table
    oof_csv = processed_dir / "final_results" / "oof_predictions.csv"
    assert oof_csv.exists(), f"OOF benchmark CSV not found: {oof_csv}"

    df_oof = pd.read_csv(oof_csv)
    saved_row = df_oof.loc[df_oof["row_index"] == row_index].iloc[0]

    assert int(saved_row["prediction"]) == expected_class_id

    saved_probs = np.array([
        float(saved_row["prob_HLT"]),
        float(saved_row["prob_CBSD"]),
        float(saved_row["prob_CMD"]),
    ], dtype=np.float64)

    # Tolerant comparison: float32 saved array vs float64 calculation
    max_prob_diff = np.max(np.abs(result["probabilities_array"] - saved_probs))
    assert max_prob_diff < 1e-5, f"Probability diff {max_prob_diff} exceeds tolerance 1e-5"
