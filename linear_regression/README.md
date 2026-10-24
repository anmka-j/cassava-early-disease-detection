# Cassava Early Disease Detection — Linear Regression Baseline

This directory contains the self-contained, validated **Tier-1 Multimodal Logistic Regression Baseline** for early cassava disease detection. It serves as the locked linear reference benchmark for evaluating subsequent non-linear and deep learning architectures (such as the upcoming `rgb_temporal_transformer`).

---

## 1. Model Architecture & Methodology

The baseline model integrates two complementary biological sensor streams through early feature concatenation and multinomial classification:

```
┌──────────────────────────────────────────────┐     ┌──────────────────────────────────────────────┐
│        Spectral Reflectance Modality         │     │            Bio-Visual RGB Modality           │
├──────────────────────────────────────────────┤     ├──────────────────────────────────────────────┤
│ • Blue Sensor : 3,648 spectral channels      │     │ • Leaf photograph (portrait / landscape)     │
│ • Green Sensor: 3,648 spectral channels      │     │ • Aspect-preserving letterbox padding to     │
│ • Per-sample Standard Normal Variate (SNV)   │     │   384 × 384 × 3 pixels                       │
│ • Full concatenation: 7,296 channels         │     │ • 56 interpretable handcrafted features:     │
│ • Supervised PLS-DA reduction (scale=True)   │     │   - RGB, HSV, CIE Lab color moments          │
│   fitted strictly per training fold          │     │   - Foliar chlorosis channel histograms      │
│                                              │     │   - Sobel gradient texture percentiles       │
│                                              │     │ • Fold-specific StandardScaler               │
└──────────────────────┬───────────────────────┘     └──────────────────────┬───────────────────────┘
                       │                                                    │
                       ▼                                                    ▼
             20 Latent Variables                                56 Scaled Visual Descriptors
                       │                                                    │
                       └──────────────────────┬─────────────────────────────┘
                                              ▼
                             Early Multimodal Feature Fusion
                                   (76 Continuous Features)
                                              │
                                              ▼
                               Multinomial Logistic Regression
                       (L2 penalty, max_iter=300, random_state=42)
                                              │
                                              ▼
                           Predicted Disease Class & Probabilities
                           [1: HLT (Healthy), 2: CBSD, 3: CMD]
```

### Key Invariants & Zero-Leakage Architecture
1. **Physical Plant Grouping (Zero Biometric Leakage)**: 
   - 5-fold cross-validation generated via `StratifiedGroupKFold` grouped strictly by 60 physical plants (`source_experiment + variety + plant`).
   - Observations from any physical plant appear exclusively in either the training fold or validation fold.
2. **Strict Transformer Parameter Isolation**:
   - `PLSDATransformer` (20 components) and vision `StandardScaler` (56 features) are fitted exclusively on the training partition of each fold.
3. **Adjudication Audit Preservation**:
   - 30 historical screenhouse label discrepancies were adjudicated (27 resolved as HLT; 3 contradictory samples from Plant 7 excluded from model training loss).
4. **Zero Feature Leakage**:
   - Identifiers, chemical/RT-PCR test values, and expert severity scores are strictly excluded from the model feature matrix.

---

## 2. Preserved Benchmark Results

Evaluated across the full 5-fold plant-grouped cross-validation benchmark (7,682 trainable observations):

| Modality / Architecture | Features | Overall Macro F1 | Early-Stage Macro F1 | Overall Accuracy | Key Diagnostic Finding |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Spectral Branch (PLS-DA)** | 20 | **0.8117 ± 0.0073** | **0.7946 ± 0.0137** | **82.88%** | Primary diagnostic driver; detects early internal cellular stress |
| **Image Branch (Handcrafted)** | 56 | **0.4387 ± 0.0103** | **0.4140 ± 0.0188** | **52.61%** | Insufficient alone; subclinical foliar symptoms lack visible lesions |
| **Multimodal Early Fusion (Baseline)** | **76** | **0.8160 ± 0.0062** | **0.7986 ± 0.0136** | **83.07%** | **Highest macro F1, lowest cross-fold variance, superior CMD detection** |

---

## 3. Directory Structure

```
linear_regression/
├── README.md               # Complete baseline documentation and reproduction guide
├── configs/
│   └── config.yaml         # Hyperparameters, feature dimensions, and path configurations
├── src/
│   ├── __init__.py
│   ├── predict_cassava.py  # Interactive CLI and programmatic inference engine
│   ├── pipeline.py         # End-to-end multimodal linear baseline pipeline
│   ├── run_step7_multimodal.py       # 5-fold training and evaluation script
│   ├── execute_step5_pls_da.py       # PLS-DA 20-component latent projection fitting
│   ├── run_step6_image_features.py   # Handcrafted 56 visual feature extraction and scaling
│   ├── consolidate_final_results.py  # Results aggregation and confusion matrix compilation
│   ├── validate_spectral_branch.py   # Spectral-only branch validation
│   ├── validate_image_branch.py      # Image-only branch validation
│   └── validate_multimodal_branch.py # Multimodal branch validation
├── notebooks/
│   └── 01_baseline_evaluation.ipynb  # Interactive evaluation of out-of-fold metrics and confusion matrix
├── data/
│   ├── README.md           # Dataset mapping and canonical shared data documentation
│   ├── pls_da/             # 20-component PLS-DA fold summaries and metadata
│   ├── image_features/     # 56 visual descriptors metadata, statistics, and fold summaries
│   └── multimodal/         # 76-D fused feature summaries and metrics
├── models/
│   ├── fold_1/             # Trained model.pkl, pls_model.pkl, scaler.pkl, metrics.json
│   ├── fold_2/
│   ├── fold_3/
│   ├── fold_4/
│   └── fold_5/
├── results/
│   ├── metrics/            # Aggregate confusion matrix, OOF predictions, per-class & fold metrics
│   └── reports/            # Audits, scientific notes, and prediction demonstration guide
└── tests/
    └── test_linear_regression.py # Automated test suite verifying artifacts, shapes, and metrics
```

---

## 4. Shared Datasets Reference

To prevent duplicating large binary datasets across different models, canonical preprocessed files are centrally stored in `data/processed/` at the repository root:

- `data/processed/cohort_metadata.csv`: Authoritative census of 7,685 observations, plant groupings, and resolved labels.
- `data/processed/fold_assignments.csv`: Frozen 5-fold `StratifiedGroupKFold` split indices.
- `data/processed/snv_bg.npy`, `snv_blue.npy`, `snv_green.npy`: Row-wise normalized spectral measurements.
- Raw images and spectrometer readings live externally at `D:/Cassava Research/Cassava_Cleaned`.

All scripts in `linear_regression/src/` automatically resolve these shared canonical paths.

---

## 5. Usage & Reproduction

### Run Automated Unit Tests
```bash
pytest linear_regression/tests/test_linear_regression.py -v
```

### Run Demonstration & Single-Sample Inference
```bash
# Predict on an existing dataset observation (Row 897 = CBSD)
python linear_regression/src/predict_cassava.py --sample-index 897

# Predict on Healthy control sample (Row 4 = HLT)
python linear_regression/src/predict_cassava.py --sample-index 4

# Predict on Cassava Mosaic Disease sample (Row 774 = CMD)
python linear_regression/src/predict_cassava.py --sample-index 774

# Manual inference with custom Blue CSV, Green CSV, and Leaf image
python linear_regression/src/predict_cassava.py --mode manual --blue-csv path/to/b.csv --green-csv path/to/g.csv --image-path path/to/leaf.jpg
```

### Re-run 5-Fold Multimodal Training & Evaluation
```bash
python linear_regression/src/run_step7_multimodal.py
```

---

## 6. Preparation for Future Models

This structure isolates all Linear Regression dependencies, scripts, artifacts, and results into `linear_regression/`. Future models (e.g. `rgb_temporal_transformer/`) will sit alongside in their own self-contained directories, referencing the shared `data/` and `src/preprocessing/` foundation without cross-model interference.
