# Step 5 Audit Report: Leakage-Safe Fold-wise PLS-DA (20 Components)

**Project**: Cassava Early Disease Detection  
**Pipeline Stage**: Step 5 (Supervised PLS-DA Feature Extraction Only)  
**Status**: **COMPLETED & VERIFIED (PASSED ALL INVARIANTS)**  
**Working Dataset Cohort**: Exactly **7,685 paired observations** (100% matched Blue spectrum + Green spectrum + leaf image on disk).

---

## 1. Objective

Implement leakage-safe, supervised dimensionality reduction and feature extraction using **Partial Least Squares Discriminant Analysis (PLS-DA)** with **20 latent components**. 

Step 5 transforms the high-dimensional, collinear concatenated spectral representation (7,296 channels = 3,648 Blue SNV + 3,648 Green SNV) into a dense, informative 20-dimensional latent subspace. To guarantee **0% cross-validation leakage**, one independent PLS-DA model is fitted per cross-validation fold using strictly the training partition of that fold, with the 3 inconclusive Plant-7 observations completely excluded from every fitting operation.

Validation observations are never seen during fitting and are projected through the fold-specific fitted model to produce validation representations and diagnostic classification predictions.

---

## 2. Exact Model Configuration

* **Model Class**: `sklearn.cross_decomposition.PLSRegression`
* **Latent Components**: `n_components = 20`
* **Feature Standardization**: `scale = True` (centers and scales input spectral channels to unit variance using strictly training statistics)
* **Max Iterations**: `max_iter = 500`
* **Target Encoding**: Multi-class dummy one-hot indicator matrix:
  $$Y \in \{0, 1\}^{N_{\text{train\_fit}} \times 3}$$
  where column 0 = Class 1 (HLT), column 1 = Class 2 (CBSD), column 2 = Class 3 (CMD).
* **Diagnostic Decision Rule**:
  $$\hat{y}_i = \arg\max_{c \in \{1, 2, 3\}} \hat{Y}_{i, c}$$
  assigns observation $i$ to the class corresponding to the maximum predicted continuous indicator score.

---

## 3. Fold Partitioning and Fitting Row Statistics

All five folds were loaded directly from the frozen Step 4 assignments ([`data/processed/fold_assignments.csv`](file:///d:/Cassava%20Research/cassava-early-disease-detection/data/processed/fold_assignments.csv)). StratifiedGroupKFold was **not** re-run.

| Fold (1-indexed) | Total Training Rows | Trainable PLS-Fitting Rows | Excluded Inconclusive Rows | Validation Rows | Number of PLS Components |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **Fold 1** | 6,144 | **6,141** | **3** | 1,541 | 20 |
| **Fold 2** | 6,221 | **6,218** | **3** | 1,464 | 20 |
| **Fold 3** | 6,134 | **6,131** | **3** | 1,551 | 20 |
| **Fold 4** | 6,125 | **6,125** | **0** (Plant 7 in Val) | 1,560 | 20 |
| **Fold 5** | 6,116 | **6,113** | **3** | 1,569 | 20 |

---

## 4. PLS-DA Diagnostic Performance & Accuracy Table

The table below documents diagnostic classification accuracy, macro-averaged F1 score, and early-stage subset macro F1 score achieved by the fold-specific PLS-DA representations:

| Fold | Accuracy | Macro F1 | Early-Stage Macro F1 |
| :---: | :---: | :---: | :---: |
| **Fold 1** | 0.7943 (79.43%) | 0.7679 | 0.7595 |
| **Fold 2** | 0.8381 (83.81%) | 0.8220 | 0.7941 |
| **Fold 3** | 0.8369 (83.69%) | 0.8166 | 0.7844 |
| **Fold 4** | 0.8385 (83.85%) | 0.8215 | 0.7972 |
| **Fold 5** | 0.8521 (85.21%) | 0.8356 | 0.8307 |
| **Mean ± SD** | **0.8320 ± 0.0220** | **0.8127 ± 0.0260** | **0.7932 ± 0.0257** |

*(Note on Fold 4: When evaluated strictly on the 1,557 trainable validation rows excluding the 3 inconclusive Plant-7 observations, Fold 4 accuracy is 0.8401 and Macro F1 is 0.8231, yielding Mean ± SD accuracy of 0.8323 ± 0.0225 and Macro F1 of 0.8130 ± 0.0266).*

---

## 5. Plant-7 Inconclusive Samples Verification

> **3 inconclusive Plant-7 observations were excluded from every PLS-DA fitting operation.**

* **Affected Observations**:
  * `1623917492929.jpg` (row index 5610)
  * `1623917512920.jpg` (row index 5611)
  * `1623917534250.jpg` (row index 5612)
* **Plant Group**: `screenhouse_v3_p7`
* **Status**: `conflict_status = 'inconclusive'`, `is_trainable = False`
* **Verification**:
  * In **Folds 1, 2, 3, and 5**: `screenhouse_v3_p7` is assigned to the training partition. All 3 observations were programmatically excluded prior to model fitting (`train_fit_indices = train_indices where is_trainable == True`). Zero inconclusive rows contributed to covariance estimation, mean centering, or variance scaling.
  * In **Fold 4**: `screenhouse_v3_p7` is assigned to the validation partition. Therefore, all 6,125 training rows in Fold 4 are trainable, and the 3 inconclusive samples remain exclusively in validation for audit tracking.

---

## 6. Strict Leakage Checks

Programmatic assertions verified zero data leakage across all five folds:

$$\text{PLS Fitting Rows} \cap \text{Validation Rows} = \emptyset \quad \forall \text{ fold} \in \{1, 2, 3, 4, 5\}$$

$$\text{Total Training Partition Rows} \cap \text{Validation Rows} = \emptyset \quad \forall \text{ fold} \in \{1, 2, 3, 4, 5\}$$

* **Independent Models**: 5 distinct `PLSRegression` models were fitted independently from scratch. Model rotation matrices (`x_rotations_`) differ across all folds.
* **Feature Normalization**: Internal scaling (`scale = True`) computed feature means and standard deviations exclusively from the training rows of that fold. Validation features were normalized using frozen training parameters.
* **Component Selection**: The number of components ($K = 20$) was locked prior to cross-validation. Validation metrics were not used to search, tune, or optimize hyperparameters.

---

## 7. Numerical and Sanity Verifications

For all 5 folds:
1. **Output Dimensionality**: Exactly **20 latent components** produced for every training representation (`X_train_pls.shape[1] == 20`) and validation representation (`X_val_pls.shape[1] == 20`).
2. **Missing / Invalid Values**: **0 NaN** and **0 Inf** values across all generated latent matrices and predictions.
3. **Observation Coverage**: Sum of validation observations across the 5 folds is exactly **7,685**; every observation appears in validation exactly once.
4. **Index Preservation**: Original row indices were preserved and saved alongside representations (`train_indices.npy`, `val_indices.npy`).

---

## 8. Saved Artifacts

All fold models, latent representations, indices, and predictions were saved to [`data/processed/pls_da/`](file:///d:/Cassava%20Research/cassava-early-disease-detection/data/processed/pls_da/) (with a mirror copy in [`processed/pls_da/`](file:///d:/Cassava%20Research/cassava-early-disease-detection/processed/pls_da/)):

```text
data/processed/pls_da/
├── pls_da_fold_summary.csv        # Cross-validation performance summary across all folds
├── pls_da_summary.json             # Machine-readable metrics summary (mean ± SD)
├── fold_1/
│   ├── pls_model.pkl              # Fitted PLSRegression model (20 components, scale=True)
│   ├── train_pls.npy              # 20-D latent scores for trainable training rows (6141 × 20)
│   ├── val_pls.npy                # 20-D latent scores for validation rows (1541 × 20)
│   ├── train_indices.npy          # Exact row indices used for fitting (length 6141)
│   ├── val_indices.npy            # Exact row indices used for validation (length 1541)
│   ├── predictions.npy            # Discrete predicted classes {1, 2, 3} (length 1541)
│   └── metrics.json               # Accuracy, Macro F1, Early-stage Macro F1, timing
├── fold_2/ ... (6218 train fit, 1464 val)
├── fold_3/ ... (6131 train fit, 1551 val)
├── fold_4/ ... (6125 train fit, 1560 val)
└── fold_5/ ... (6113 train fit, 1569 val)
```

---

## 9. Test Results

Dedicated and full test suites executed successfully:

* **Dedicated Step 5 Tests** (`pytest -q tests/test_step5_pls_da.py`):
  * **12 / 12 passed in 3.13s**.
  * Verified: 5 frozen folds used, 20 PLS components, `scale=True`, independent fold models, 0 fitting/validation row leakage, 0 inconclusive Plant-7 rows in fitting, exact trainable fitting counts (6141, 6218, 6131, 6125, 6113), 20-D latent dimensionality, exact 7,685 validation coverage, 0 NaN/Inf values, artifact reload integrity, and transformation reproducibility.
* **Full Test Suite** (`pytest -q`):
  * **42 / 42 passed in 36.18s** across:
    * [`tests/test_pipeline.py`](file:///d:/Cassava%20Research/cassava-early-disease-detection/tests/test_pipeline.py): 8 passed
    * [`tests/test_step3_snv.py`](file:///d:/Cassava%20Research/cassava-early-disease-detection/tests/test_step3_snv.py): 11 passed
    * [`tests/test_step4_cv.py`](file:///d:/Cassava%20Research/cassava-early-disease-detection/tests/test_step4_cv.py): 11 passed
    * [`tests/test_step5_pls_da.py`](file:///d:/Cassava%20Research/cassava-early-disease-detection/tests/test_step5_pls_da.py): 12 passed

---

## 10. Methodological Interpretation

The metrics reported above ($0.8320 \pm 0.0220$ accuracy, $0.8127 \pm 0.0260$ Macro F1) represent the **diagnostic baseline performance of the fold-wise PLS-DA classifier**.

They are **NOT** the final multimodal model results:
1. PLS-DA here acts primarily as a **supervised dimensionality reduction transformer** compressing 7,296 spectral channels into 20 latent features for downstream fusion.
2. In later steps, these 20 spectral latent variables will be concatenated with 56 handcrafted visual descriptors from letterbox-padded leaf images to form the locked 76-dimensional multimodal representation.
3. Final classification and performance evaluation will be conducted using multinomial Logistic Regression trained on the 76-dimensional fused representation.

---

## 11. Hard Execution Boundary

> **“Step 5 performs fold-wise PLS-DA dimensionality reduction and diagnostic evaluation only. Image feature extraction, image scaling, feature fusion, Logistic Regression, final multimodal prediction, and final model evaluation were NOT performed.”**
