# Step 3 Audit Report: Standard Normal Variate (SNV) Preprocessing

**Project**: Cassava Early Disease Detection  
**Pipeline Stage**: Step 3 (SNV Preprocessing Only)  
**Status**: **COMPLETED & VERIFIED (PASSED ALL INVARIANTS)**  
**Working Dataset Cohort**: Exactly **7,685 paired observations** (100% matched Blue spectrum + Green spectrum + leaf image on disk).

---

## 1. Input Specifications

The input data represents the validated paired multimodal cohort locked from Step 1 and Step 2:

* **Blue Raw Spectral Matrix Shape**: `(7685, 3648)`
* **Green Raw Spectral Matrix Shape**: `(7685, 3648)`
* **Spectral Dimensionality**: Exactly **3,648 spectral channels** per observation per modality (indices 5–3652).
* **Cohort Size**: Exactly **7,685 paired observations**:
  * **Trainable Observations**: **7,682** (`is_trainable = True`)
  * **Inconclusive Observations**: **3** (`is_trainable = False`, Screenhouse Week 11 Plant 7 conflict samples retained for audit)
* **Static Macro Plant Groups**: Exactly **59** physical plant groups (30 Field, 29 Screenhouse).
* **Observed Zeros in Raw Input**:
  * **Blue Channel**: 1,337,842 zero-valued readings out of 28,034,880 (4.772%)
  * **Green Channel**: 1,248,977 zero-valued readings out of 28,034,880 (4.455%)
  * **Imputation Status**: **Zero imputation performed**. Observed zeros are preserved as genuine physical detector floor readings without fabrication.
* **Pre-Transformation Variance Check**:
  * Blue channel row standard deviations: $\min = 7.872063$, $\max = 33.517609$
  * Green channel row standard deviations: $\min = 7.744660$, $\max = 35.144128$
  * Observations with zero variance ($\sigma_i = 0$): **0** (strictly zero occurrences across all 7,685 rows).

---

## 2. SNV Method

Standard Normal Variate (SNV) preprocessing is applied **independently** to each individual observation (row-wise), operating separately on each modality without population statistics or cross-sample parameter estimation.

### Exact Mathematical Formulation

For observation $i \in \{1, \dots, 7685\}$ and spectral channel $j \in \{1, \dots, M\}$ (where $M = 3648$):

$$x'_{i,j} = \frac{x_{i,j} - \mu_i}{\sigma_i}$$

where:

$$\mu_i = \frac{1}{M} \sum_{j=1}^{M} x_{i,j}$$

$$\sigma_i = \sqrt{\frac{1}{M} \sum_{j=1}^{M} (x_{i,j} - \mu_i)^2}$$

### Processing Sequence
1. Transform Blue raw spectra:
   $$X_{B,\text{SNV}} = \text{SNV}(X_B) \in \mathbb{R}^{7685 \times 3648}$$
2. Transform Green raw spectra:
   $$X_{G,\text{SNV}} = \text{SNV}(X_G) \in \mathbb{R}^{7685 \times 3648}$$
3. Feature concatenation:
   $$X_{BG,\text{SNV}} = X_{B,\text{SNV}} \;\|\; X_{G,\text{SNV}} \in \mathbb{R}^{7685 \times 7296}$$

### Leakage and Zero-Variance Guarantees
* **Zero Leakage**: SNV does not compute global or fold-level population statistics. Transforming sample $i$ depends strictly on sample $i$'s own 3,648 wavelengths, ensuring zero cross-validation leakage.
* **No Arbitrary Stabilization**: The function verifies $\sigma_i > 0$ and halts with an explicit error rather than silently injecting an arbitrary stabilizer $\epsilon$ or replacing zeros.

---

## 3. Output Specifications

The transformed spectral arrays and metadata index were verified and exported:

* **Blue SNV Matrix Shape**: `(7685, 3648)`
* **Green SNV Matrix Shape**: `(7685, 3648)`
* **Concatenated B+G SNV Matrix Shape**: `(7685, 7296)`
* **Output Artifacts Generated**:
  * `data/processed/snv_blue.npy` (106.9 MB, float32)
  * `data/processed/snv_green.npy` (106.9 MB, float32)
  * `data/processed/snv_bg.npy` (213.9 MB, float32)
  * `data/processed/cohort_metadata.csv` (2.4 MB, 7,685 rows preserving observation provenance and Step 2 audit columns)
  * Mirror copy in root `processed/` directory for direct path compatibility.

---

## 4. Numerical Validation

Transformation accuracy was mathematically verified on every individual row using floating-point tolerance $\tau = 1 \times 10^{-6}$.

### Blue SNV Matrix Numerical Verification

| Metric | Measured Value | Theoretical Target | Status |
| :--- | :---: | :---: | :---: |
| **Minimum Absolute Row Mean** | $3.65 \times 10^{-19}$ | $0.0$ | **PASSED** |
| **Maximum Absolute Row Mean** | $1.03 \times 10^{-14}$ | $0.0$ | **PASSED** |
| **Minimum Row Standard Deviation** | $1.0000000000$ | $1.0$ | **PASSED** |
| **Maximum Row Standard Deviation** | $1.0000000000$ | $1.0$ | **PASSED** |
| **Rows Failing Mean Tolerance ($>\tau$)** | **0** / 7,685 | 0 | **PASSED** |
| **Rows Failing Std Tolerance ($|s - 1| > \tau$)** | **0** / 7,685 | 0 | **PASSED** |
| **Total Blue Numerical Failures** | **0** / 7,685 (0.00%) | 0 | **PASSED** |

### Green SNV Matrix Numerical Verification

| Metric | Measured Value | Theoretical Target | Status |
| :--- | :---: | :---: | :---: |
| **Minimum Absolute Row Mean** | $2.74 \times 10^{-19}$ | $0.0$ | **PASSED** |
| **Maximum Absolute Row Mean** | $1.13 \times 10^{-14}$ | $0.0$ | **PASSED** |
| **Minimum Row Standard Deviation** | $1.0000000000$ | $1.0$ | **PASSED** |
| **Maximum Row Standard Deviation** | $1.0000000000$ | $1.0$ | **PASSED** |
| **Rows Failing Mean Tolerance ($>\tau$)** | **0** / 7,685 | 0 | **PASSED** |
| **Rows Failing Std Tolerance ($|s - 1| > \tau$)** | **0** / 7,685 | 0 | **PASSED** |
| **Total Green Numerical Failures** | **0** / 7,685 (0.00%) | 0 | **PASSED** |

---

## 5. Data Integrity & Invariants Confirmation

* **Observation Retention**: Exactly **7,685 observations** retained (0 observations dropped, added, or filtered).
* **Row Ordering**: 100% identical row ordering maintained between Blue spectra, Green spectra, leaf image filepaths, and metadata (`join_key` order verified identical via `np.testing.assert_array_equal`).
* **Zero Imputation**: **0 zeros imputed**. All observed zero values operate as physical sensor baseline readings within the SNV formula.
* **Target Labels**: Target disease labels are 100% preserved from Step 2 adjudication:
  * Class 1 (Healthy / HLT): **3,612** (47.00%)
  * Class 2 (Cassava Brown Streak Disease / CBSD): **1,939** (25.23%)
  * Class 3 (Cassava Mosaic Disease / CMD): **2,134** (27.77%)
* **Trainable Mask**:
  * Trainable observations: **7,682** (`is_trainable = True`)
  * Inconclusive observations: **3** (`is_trainable = False`, Screenhouse Week 11 Plant 7)
* **Plant Grouping**: Exactly **59 macro plant groups** preserved without alteration:
  * Field: 30 groups (`field_v1_p1` through `field_v3_p10`)
  * Screenhouse: 29 groups (`screenhouse_v1_p1` through `screenhouse_v3_p10`, Plant 10 absent in V1)
* **Deterministic Reproducibility**: Verified bit-for-bit identical outputs upon repeated execution.

---

## 6. Execution Boundary

> **“Step 3 performs SNV preprocessing only. PLS-DA, image feature extraction, scaling, feature fusion, Logistic Regression, prediction, and evaluation were NOT performed.”**

---

## 7. Verification Summary

* **Dedicated Test Suite**: [`tests/test_step3_snv.py`](file:///d:/Cassava%20Research/cassava-early-disease-detection/tests/test_step3_snv.py) (11 tests passed in 27.5s).
* **Full Repository Test Suite**: 19 tests passed in 42.2s (`test_pipeline.py` + `test_step3_snv.py`).
* **Artifact Provenance**: Preserved in [`data/processed/cohort_metadata.csv`](file:///d:/Cassava%20Research/cassava-early-disease-detection/data/processed/cohort_metadata.csv) and [`processed/cohort_metadata.csv`](file:///d:/Cassava%20Research/cassava-early-disease-detection/processed/cohort_metadata.csv).
