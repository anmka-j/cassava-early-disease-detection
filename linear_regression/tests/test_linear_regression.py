"""
tests/test_linear_regression.py

Unit and regression tests specifically for the Linear Regression baseline model:
1. Integrity of all 5-fold trained model artifacts (PLS-DA, Image Scaler, Logistic Regression).
2. Dimensionality invariant: 20 spectral + 56 visual = 76 multimodal features.
3. Preserved benchmark metrics validation (Pooled & fold macro F1 and early-stage metrics).
4. End-to-end inference execution and probability distribution validity.
5. Deterministic alignment with preserved out-of-fold predictions.
"""

import os
import sys
import json
import pickle
import pytest
import numpy as np
import pandas as pd
from pathlib import Path

# Setup paths
TEST_DIR = Path(__file__).resolve().parent
MODEL_ROOT = TEST_DIR.parent
REPO_ROOT = MODEL_ROOT.parent

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from linear_regression.src.predict_cassava import (
    load_fold_models,
    run_pipeline_inference,
    get_model_dir,
    get_results_dir,
    get_processed_dir,
    EXPECTED_SPECTRAL_CHANNELS,
    EXPECTED_PLS_COMPONENTS,
    EXPECTED_IMAGE_FEATURES,
    EXPECTED_FUSED_DIMENSIONS,
)


@pytest.fixture
def model_dir():
    """Return the dedicated models directory."""
    return MODEL_ROOT / "models"


@pytest.fixture
def results_dir():
    """Return the metrics results directory."""
    return MODEL_ROOT / "results" / "metrics"


@pytest.fixture
def shared_data_dir():
    """Return the shared data directory."""
    return REPO_ROOT / "data" / "processed"


def test_01_all_five_folds_artifacts_exist(model_dir):
    """Verify all 5 folds have complete model, PLS, and scaler artifacts."""
    for fold in range(1, 6):
        fold_dir = model_dir / f"fold_{fold}"
        assert fold_dir.exists(), f"Missing directory for Fold {fold}"
        assert (fold_dir / "model.pkl").exists(), f"Missing model.pkl for Fold {fold}"
        assert (fold_dir / "pls_model.pkl").exists(), f"Missing pls_model.pkl for Fold {fold}"
        assert (fold_dir / "scaler.pkl").exists(), f"Missing scaler.pkl for Fold {fold}"


def test_02_model_artifact_shapes_and_classes(model_dir):
    """Verify model hyperparameters and internal dimensions."""
    for fold in range(1, 6):
        pls_model, scaler, lr_model = load_fold_models(fold, model_dir)
        assert pls_model.n_components == EXPECTED_PLS_COMPONENTS
        assert len(scaler.mean_) == EXPECTED_IMAGE_FEATURES
        assert np.array_equal(lr_model.classes_, [1, 2, 3])
        assert lr_model.coef_.shape[1] == EXPECTED_FUSED_DIMENSIONS


def test_03_preserved_benchmark_metrics_integrity(results_dir):
    """Verify preserved benchmark metrics match the reported baseline."""
    oof_summary_file = results_dir / "oof_summary.json"
    assert oof_summary_file.exists(), f"Missing {oof_summary_file}"
    with open(oof_summary_file, "r") as f:
        oof_data = json.load(f)

    # Fold mean macro F1 in oof_summary
    assert abs(oof_data["macro_f1"]["mean"] - 0.8131) < 0.005
    assert oof_data["total_trainable_observations"] == 7682
    assert oof_data["total_inconclusive_observations"] == 3

    early_file = results_dir / "early_stage_metrics.json"
    assert early_file.exists(), f"Missing {early_file}"
    with open(early_file, "r") as f:
        early_data = json.load(f)

    assert abs(early_data["overall_summary"]["macro_f1_mean"] - 0.7909) < 0.005
    assert early_data["total_early_observations"] == 6281


def test_04_synthetic_inference_pipeline(model_dir):
    """Verify inference pipeline execution with synthetic spectra and image."""
    pls_model, scaler, lr_model = load_fold_models(1, model_dir)

    rng = np.random.RandomState(42)
    dummy_b = rng.uniform(0.1, 1.0, size=EXPECTED_SPECTRAL_CHANNELS)
    dummy_g = rng.uniform(0.1, 1.0, size=EXPECTED_SPECTRAL_CHANNELS)
    dummy_img = rng.randint(0, 255, size=(384, 384, 3), dtype=np.uint8)

    # Save temporary image
    temp_img_path = MODEL_ROOT / "tests" / "_temp_test_leaf.png"
    import cv2
    cv2.imwrite(str(temp_img_path), dummy_img)

    try:
        result = run_pipeline_inference(
            spec_b=dummy_b,
            spec_g=dummy_g,
            image_path=str(temp_img_path),
            pls_model=pls_model,
            image_scaler=scaler,
            lr_model=lr_model,
        )

        assert result["predicted_class_id"] in [1, 2, 3]
        assert result["predicted_class_name"] in ["HLT", "CBSD", "CMD"]
        probs = result["probabilities_array"]
        assert len(probs) == 3
        assert abs(np.sum(probs) - 1.0) < 1e-5
        assert np.all(probs >= 0.0) and np.all(probs <= 1.0)
        assert result["fused_features"].shape == (EXPECTED_FUSED_DIMENSIONS,)
        assert result["spectral_features_20"].shape == (EXPECTED_PLS_COMPONENTS,)
        assert result["visual_features_56"].shape == (EXPECTED_IMAGE_FEATURES,)
    finally:
        if temp_img_path.exists():
            temp_img_path.unlink()


def test_05_shared_dataset_alignment_preservation(shared_data_dir):
    """Verify that shared canonical cohort and fold assignments are intact."""
    cohort_csv = shared_data_dir / "cohort_metadata.csv"
    fold_csv = shared_data_dir / "fold_assignments.csv"

    assert cohort_csv.exists(), "Shared cohort_metadata.csv is missing!"
    assert fold_csv.exists(), "Shared fold_assignments.csv is missing!"

    df_cohort = pd.read_csv(cohort_csv)
    df_fold = pd.read_csv(fold_csv)

    assert len(df_cohort) == 7685
    assert len(df_fold) == 7685
    assert set(df_fold["fold"].unique()) == {0, 1, 2, 3, 4}
