# Cassava Early Disease Detection: Inference and Demonstration Guide

This guide explains how to run the locked **Tier-1 Multimodal (Spectral + Image) Logistic Regression** inference script, test existing dataset observations, change or override leaf images, and supply new external measurements.

---

## 1. Quick Start

Run the prediction demo directly from the repository root:

```powershell
python scripts/predict_cassava.py
```

By default, the script loads observation row **`897`** (a Cassava Brown Streak Disease sample held out in Validation Fold 1), extracts its raw Blue and Green spectrometer readings from the dataset CSV files, letterboxes its recorded photograph to 384×384, applies the frozen Fold 1 PLS-DA and StandardScaler transformations, fuses them into a 76-dimensional vector, and outputs the diagnosis.

---

## 2. Configuration Options

At the top of [`scripts/predict_cassava.py`](file:///d:/Cassava%20Research/cassava-early-disease-detection/scripts/predict_cassava.py), you can edit several variables directly:

```python
# Mode: "dataset" (demonstration on existing cohort sample) or "manual" (user-supplied files)
MODE = "dataset"

# Observation row index to demonstrate (0 to 7684)
SAMPLE_ROW_INDEX = 897

# Leaf image path override (None to use the observation's recorded image)
IMAGE_PATH = None
```

### Notable Sample Indices to Test (from Validation Fold 1)
- **Row `4`**: Healthy (`HLT`) leaf (`A1HLT2Ra2b`, field)
- **Row `897`**: Cassava Brown Streak Disease (`CBSD`) leaf (`A4CBSD1Ra1b`, field)
- **Row `774`**: Cassava Mosaic Disease (`CMD`) leaf (`B3CMD10Ra1b`, field)

---

## 3. Command-Line Options

You can also override settings dynamically via CLI flags without modifying the code:

### Select a Specific Dataset Observation
```powershell
# Test a Healthy sample
python scripts/predict_cassava.py --sample-index 4

# Test a CBSD sample
python scripts/predict_cassava.py --sample-index 897

# Test a CMD sample
python scripts/predict_cassava.py --sample-index 774
```

### Change or Override the Leaf Image Path
To test how visual symptoms impact prediction, you can provide an alternate image:

```powershell
python scripts/predict_cassava.py --sample-index 897 --image-path "D:/Cassava Research/Cassava_Cleaned/combined_leaf_images/HLT/1627629852362.jpg"
```

> **Note on Image Mismatch:** If the supplied image differs from the observation's recorded photograph, the script prints an explicit alignment warning:
> ```text
> !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
> INPUT ALIGNMENT WARNING:
>   The image path provided differs from the observation's recorded image.
>   Warning: Blue spectrum, Green spectrum, and image may not represent the same physical leaf!
> !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
> ```

### Interactive Image Prompt at Runtime
To review or paste an image path interactively:
```powershell
python scripts/predict_cassava.py --interactive-image
```

---

## 4. Manual Input Mode (External Measurements)

For new or external leaves, both spectroscopy channels and a photograph are strictly required:

```powershell
python scripts/predict_cassava.py --mode manual --blue-csv path/to/blue_spectrum.csv --green-csv path/to/green_spectrum.csv --image-path path/to/leaf_photo.jpg
```

### Input Requirements for Manual Mode:
1. **Blue Spectrum**: Exactly **3,648** finite numeric values (CSV file or comma-separated line).
2. **Green Spectrum**: Exactly **3,648** finite numeric values (CSV file or comma-separated line).
3. **Leaf Image**: A valid JPEG or PNG photograph on disk.
4. **Fold Model**: By default, uses Fold 1 artifacts (`--fold 1`). Folds 1 through 5 are selectable.

---

## 5. Model Architecture & Loaded Artifacts

For any observation, the script identifies its assigned plant-grouped validation fold and loads the matching fold-specific artifacts:

| Stage | Input Dimension | Output Dimension | Loaded Artifact |
| :--- | :---: | :---: | :--- |
| **Spectral SNV** | 3,648 (B) + 3,648 (G) | 7,296 | Per-sample formula ($ddof=0$) |
| **PLS-DA Projection** | 7,296 | 20 | `processed/pls_da/fold_{k}/pls_model.pkl` |
| **Image Descriptors** | 384 × 384 RGB | 56 | Handcrafted visual extractor |
| **Image Standardization** | 56 | 56 | `processed/image_features/fold_{k}/scaler.pkl` |
| **Multimodal Early Fusion** | 20 + 56 | 76 | Concatenation vector |
| **Classifier** | 76 | 3 probabilities | `processed/multimodal/fold_{k}/model.pkl` |

Class mapping is strictly preserved: **1 = HLT (Healthy)**, **2 = CBSD (Brown Streak)**, **3 = CMD (Mosaic Disease)**.

---

## 6. Diagnostic Certainty & Limitations

- **Probabilities are Statistical Estimates**: Model confidence scores reflect statistical likelihoods under the calibrated multinomial logistic regression, not guaranteed laboratory confirmation.
- **Multimodal Dependency**: RGB leaf imagery alone cannot detect asymptomatic or subclinical infections. High diagnostic reliability requires paired spectral reflectance scans.
- **Controlled vs Unseen Environments**: Predictions on existing dataset samples reproduce verified cross-validation benchmarks. Performance on genuinely unseen external farms or novel lighting environments depends on adherence to standardized spectrometer calibration and leaf imaging protocols.
