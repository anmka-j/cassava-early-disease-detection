# Cassava Early Disease Detection
## Final Preprocessing, Feature Engineering, and Prediction Pipeline

This document outlines the finalized, locked data processing, feature extraction, and prediction pipeline for the **Cassava Early Disease Detection** project. It is intended as a high-level, practical guide to how the system operates from raw sensor inputs to final diagnosis.

---

### Core Concept

> **Spectral reflectance serves as our primary diagnostic signal for early disease detection, while leaf imagery provides complementary morphological and color context. Both modalities are preprocessed independently, transformed into compact feature representations, fused into a single 76-dimensional vector, and classified into Healthy (HLT), Cassava Brown Streak Disease (CBSD), or Cassava Mosaic Disease (CMD).**

---

### 1. Data Alignment & Integrity (Before Training)

* **Physical Observation Alignment**: Each biological leaf observation pairs three raw inputs:
  1. A Blue-channel spectrometer scan (**B spectrum**).
  2. A Green-channel spectrometer scan (**G spectrum**).
  3. A visible RGB photograph (**cassava leaf image**).
* **Full Dataset Census**: 7,685 physical observations are aligned across both field (3,636) and screenhouse (4,049) experimental environments.
* **Label Conflict Adjudication**: 
  * 30 historical Week-11 screenhouse label discrepancies between B and G channels were audited: 27 were resolved as Healthy (HLT), while 3 contradictory samples from Plant 7 are marked inconclusive and excluded from model training loss.
  * Per mentor and domain-expert decision, HLT observations with high chemical/RT-PCR test values are **retained in the training cohort**; the intended dataset is trained as a whole (**7,682 trainable observations**).
* **Strict Feature Isolation (Zero Target Leakage)**: 
  * `chemical_test`, `expert_score`, `treatment_group`, image filepaths, and sample identifiers are **strictly excluded from the model feature matrix**. They are preserved purely as audit, validation grouping, and evaluation metadata.

---

### 2. Feature Engineering Pipeline

#### A. Spectral Branch (7,296 → 20 features)
1. **Full Range Retention**: Each channel (B and G) contains **3,648 spectral channels** across indices 5–3652. All channels are retained without edge trimming, preserving critical early pigment absorption signatures.
2. **Zero Handling**: Detector zero readings are retained as valid physical measurement outcomes (sensor floor) rather than imputed or deleted.
3. **Standard Normal Variate (SNV)**: Applied independently per spectrum (row-wise) to B and G channels. SNV mean-centers and variance-scales each leaf scan, neutralizing ambient sunlight and scattering variations without sample-to-sample leakage.
4. **Channel Concatenation**: The normalized B and G spectra are concatenated side-by-side:
   $$\text{3,648 (B)} + \text{3,648 (G)} = \text{7,296 spectral features}$$
5. **Supervised Latent Projection (PLS-DA)**: Partial Least Squares Discriminant Analysis with **20 latent components** (`scale=True`) compresses the 7,296 collinear channels into **20 compact spectral features**. PLS-DA is fitted strictly inside each training fold to prevent cross-validation leakage.

#### B. Image Branch (Raw RGB → 56 features)
1. **Aspect-Preserving Letterbox**: 62.9% of leaf photographs are non-square (portrait or landscape). To prevent distorting lesion circularity and vein clearing angles, images are resized proportionally with symmetric zero-padding (letterboxing) to a fixed **384 × 384 × 3 pixels**.
2. **56 Handcrafted Visual Descriptors**: Rather than heavy neural backbones that risk overfitting, 56 interpretable bio-visual features are extracted from the unpadded leaf tissue:
   * RGB, HSV, and CIE Lab color moments (mean, standard deviation, skewness).
   * Color channel histograms capturing foliar chlorosis.
   * Sobel gradient magnitude percentiles capturing edge texture and mosaic wrinkling.
3. **Standardization**: Features are standardized using `StandardScaler`, fitted strictly on training data within each fold.

---

### 3. Multimodal Feature Fusion & Classification

* **Early Feature Concatenation**: The 20 spectral latent variables and 56 standardized visual descriptors are merged into a single vector:
  $$\text{20 Spectral Features} + \text{56 Visual Features} = \text{76 Fused Multimodal Features}$$
* **Classifier**: A multinomial **Logistic Regression** model (`max_iter=300`, `random_state=42`) trained on the 76-dimensional representation.
* **Output**:
  * Predicted Disease Class: **HLT (Healthy)**, **CBSD (Brown Streak)**, or **CMD (Mosaic Disease)**.
  * Predicted class probability distribution (confidence scores for each diagnosis).

---

### 4. Validation Strategy & Leakage Prevention

* **Plant-Grouped Cross-Validation**: Multiple leaves are measured from the same physical plant across 15–19 weeks. A naive random split would leak a plant's baseline optical profile between training and test sets.
* **5-Fold `StratifiedGroupKFold`**: Grouped strictly by the 60 physical plants (`source_experiment + variety + plant`) with stratified class balance. Leaves from any physical plant appear exclusively in the training fold OR the validation fold, guaranteeing **0% biometric plant leakage**.
* **Strict Parameter Encapsulation**: All transformations that learn parameters (`PLSDATransformer`, `StandardScaler`, Logistic Regression) are fitted **only** on the training fold and applied to validation data without modification.
* **Evaluation Metrics**:
  * **Overall Macro F1**: Assessed across all validation samples and severity grades.
  * **Early-Stage Macro F1**: Assessed specifically on the project's established early/subclinical evaluation subset (healthy controls plus asymptomatic pathogen-inoculated leaves with `expert_score == 1.0`).

---

### 5. Final Validated Benchmark Results

Evaluated across the full 5-fold plant-grouped cross-validation benchmark:

| Approach / Architecture | Features | Overall Macro F1 | Early-Stage Macro F1 | Key Finding |
| :--- | :---: | :---: | :---: | :--- |
| **Spectral-Only (PLS-DA 20)** | 20 | **0.8117 ± 0.0073** | **0.7946 ± 0.0137** | Strongest single sensor; detects internal physiological stress |
| **Image-Only (384×384)** | 56 | **0.4387 ± 0.0103** | **0.4140 ± 0.0188** | Insufficient alone; subclinical lesions are invisible to RGB cameras |
| **Multimodal Early Fusion** | **76** | **0.8160 ± 0.0062** | **0.7986 ± 0.0136** | **Highest performance; lowest cross-fold variance; best CMD recall** |

*Takeaway*: Combining imagery with spectroscopy provides a **small but consistent performance gain across all 5 validation folds**, stabilizes variance across unseen plants, and significantly boosts detection of difficult Cassava Mosaic Disease (CMD) cases by pairing foliar texture with internal reflectance.

---

### 6. End-to-End Prediction Flow Diagram

```text
====================================================================================
                             END-TO-END PREDICTION FLOW
====================================================================================

      Blue Spectrum (3,648 ch) ──┐
                                 ├─→ Independent Per-Sample SNV
     Green Spectrum (3,648 ch) ──┘
                                      │
                                      ▼
                           7,296 Spectral Features
                                      │
                                      ▼
                        PLS-DA (20 Latent Components)
                                      │
                                      ▼
                            20 Spectral Features
                                      │
                                      ├────────────────────────┐
                                      │                        │
      Raw Leaf Image                  │                        ▼
            │                         │            76 Fused Multimodal Features
            ▼                         │                        │
   Aspect-Preserving Letterbox        │                        ▼
            │                         │              Logistic Regression
            ▼                         │                        │
     384 × 384 Pixels                 │                        ▼
            │                         │               Disease Diagnosis:
            ▼                         │           HLT (Healthy)
   56 Visual Descriptors              │           CBSD (Brown Streak)
            │                         │           CMD (Mosaic Disease)
            ▼                         │                        +
    StandardScaler()                  │            Class Probabilities / Confidence
            │                         │
            ▼                         │
   56 Visual Features ────────────────┘

====================================================================================
```
