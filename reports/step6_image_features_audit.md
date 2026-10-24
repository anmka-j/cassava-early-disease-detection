# Step 6 Audit Report: Leakage-Safe Handcrafted Image Feature Extraction & Fold-Wise Standardization

**Project**: Cassava Early Disease Detection  
**Pipeline Stage**: Step 6 (Handcrafted Image Features & Fold-Wise StandardScaler Only)  
**Status**: **COMPLETED & VERIFIED (PASSED ALL INVARIANTS)**  
**Working Dataset Cohort**: Exactly **7,685 paired observations** (100% matched Blue spectrum + Green spectrum + verified leaf image on disk).

---

## 1. Dataset & Image Cohort Verification

* **Total Observations**: Exactly **7,685** observations in the locked master cohort ([`data/processed/cohort_metadata.csv`](file:///d:/Cassava%20Research/cassava-early-disease-detection/data/processed/cohort_metadata.csv)).
* **Images on Disk**: Exactly **7,685 / 7,685 (100.00%)** verified present, readable, and non-corrupt in `combined_leaf_images/`.
* **Missing Images**: **0**.
* **Unreadable Images**: **0**.
* **Zero Silent Row Drops**: The cohort maintains 100% alignment across:
  $$\text{row\_index} \longleftrightarrow \text{image\_name} \longleftrightarrow \text{class} \longleftrightarrow \text{plant\_group} \longleftrightarrow \text{fold} \longleftrightarrow \text{is\_trainable}$$

---

## 2. Locked Image Preprocessing & Padding Isolation

### Aspect-Preserving Letterbox (384 × 384 Canvas)
Leaf images have heterogeneous dimensions and orientations. To preserve morphological leaf structure without distortion:
- Images are scaled uniformly such that the maximal dimension equals 384 pixels, maintaining the exact native aspect ratio:
  $$s = \min\left(\frac{384}{H_{\text{orig}}}, \frac{384}{W_{\text{orig}}}\right)$$
- The scaled image is centered on a fixed $384 \times 384 \times 3$ canvas with constant zero (black) padding:
  $$(0, 0, 0)_{\text{RGB}}$$
- **Strictly Prohibited**: No non-uniform stretching, no random cropping, no random rotation, no horizontal/vertical flipping, no color jitter, and no deep neural embeddings.

### Contamination-Free Padding Handling
Artificial letterbox borders create sharp artificial intensity discontinuities that would severely corrupt texture and color statistics if included.
- **Leaf Mask Identification**:
  $$\text{mask}_{h, w} = \bigvee_{c \in \{R, G, B\}} \left(I_{h, w, c} > 0\right)$$
  Because the letterbox padding is strictly $(0, 0, 0)$, this boolean mask isolates the true leaf pixels.
- **Statistical Moments**: Computed exclusively over $\text{mask}$ leaf pixels ($I_{\text{mask}}$).
- **Sobel Texture Gradients**: Computed on grayscale image, but gradient magnitude percentiles, standard deviations, and directional gradients are sampled **strictly on non-padded leaf pixels**:
  $$\text{mag}_{\text{leaf}} = \sqrt{(\nabla_x I)^2 + (\nabla_y I)^2}\Big|_{\text{mask}}$$
  The zero padding does **not** contribute to any texture feature.

---

## 3. Locked 56-Dimension Handcrafted Visual Descriptor Set

The feature extraction branch computes exactly **56 handcrafted biological descriptors** grouped into 5 categories:

1. **RGB Color Statistics (9 features)**:
   - Mean, standard deviation, and skewness for Red, Green, and Blue channels computed across leaf pixels.
2. **HSV Color Statistics (9 features)**:
   - Mean, standard deviation, and skewness for Hue, Saturation, and Value channels.
3. **CIE-Lab Color Statistics (9 features)**:
   - Mean, standard deviation, and skewness for Lightness ($L^*$), green-red axis ($a^*$), and blue-yellow axis ($b^*$). (Crucial for chlorosis and mosaic necrosis patterns).
4. **Color Histograms (20 features)**:
   - 10 density-normalized bins for Hue (range $[0, 180]$).
   - 10 density-normalized bins for Saturation (range $[0, 256]$).
5. **Sobel Gradient Texture Descriptors (9 features)**:
   - Mean gradient magnitude.
   - Standard deviation of gradient magnitude.
   - Interquartile range (IQR: 75th percentile $-$ 25th percentile) of gradient magnitude.
   - Maximum gradient magnitude.
   - Mean horizontal gradient ($\nabla_x$).
   - Mean vertical gradient ($\nabla_y$).
   - Standard deviation of horizontal gradient ($\sigma_{\nabla_x}$).
   - Standard deviation of vertical gradient ($\sigma_{\nabla_y}$).
   - 90th percentile of gradient magnitude.

**Total Dimensionality**: $9 + 9 + 9 + 20 + 9 = \mathbf{56}$.  
No features were added, removed, or selected based on validation performance.

---

## 4. Complete List of 56 Feature Names

Saved explicitly in [`data/processed/image_features/feature_names.json`](file:///d:/Cassava%20Research/cassava-early-disease-detection/data/processed/image_features/feature_names.json):

```json
[
  "rgb_r_mean", "rgb_r_std", "rgb_r_skew",
  "rgb_g_mean", "rgb_g_std", "rgb_g_skew",
  "rgb_b_mean", "rgb_b_std", "rgb_b_skew",
  "hsv_h_mean", "hsv_h_std", "hsv_h_skew",
  "hsv_s_mean", "hsv_s_std", "hsv_s_skew",
  "hsv_v_mean", "hsv_v_std", "hsv_v_skew",
  "lab_l_mean", "lab_l_std", "lab_l_skew",
  "lab_a_mean", "lab_a_std", "lab_a_skew",
  "lab_b_mean", "lab_b_std", "lab_b_skew",
  "hsv_h_hist_bin_0", "hsv_h_hist_bin_1", "hsv_h_hist_bin_2", "hsv_h_hist_bin_3", "hsv_h_hist_bin_4",
  "hsv_h_hist_bin_5", "hsv_h_hist_bin_6", "hsv_h_hist_bin_7", "hsv_h_hist_bin_8", "hsv_h_hist_bin_9",
  "hsv_s_hist_bin_0", "hsv_s_hist_bin_1", "hsv_s_hist_bin_2", "hsv_s_hist_bin_3", "hsv_s_hist_bin_4",
  "hsv_s_hist_bin_5", "hsv_s_hist_bin_6", "hsv_s_hist_bin_7", "hsv_s_hist_bin_8", "hsv_s_hist_bin_9",
  "sobel_mag_mean", "sobel_mag_std", "sobel_mag_iqr", "sobel_mag_max",
  "sobel_dx_mean", "sobel_dy_mean", "sobel_dx_std", "sobel_dy_std", "sobel_mag_p90"
]
```

---

## 5. Raw Feature Matrix Statistics

* **Shape**: Exactly `(7685, 56)` (`float32`).
* **Missing Values**: **0 NaN**.
* **Infinite Values**: **0 Inf**.
* **Row/Index Alignment**: Exactly matches `cohort_metadata.csv` and `fold_assignments.csv` row-for-row.

### Summary Statistics Table for the 56 Raw Features

| Index | Feature Name | Min | Max | Mean | Std |
| :---: | :--- | :---: | :---: | :---: | :---: |
| 0 | `rgb_r_mean` | 61.0156 | 230.9951 | 147.3196 | 28.7508 |
| 1 | `rgb_r_std` | 24.3012 | 105.0329 | 74.4197 | 11.0864 |
| 2 | `rgb_r_skew` | -2.6307 | 1.7691 | -0.0517 | 0.4082 |
| 3 | `rgb_g_mean` | 53.4373 | 242.3606 | 161.6731 | 26.9828 |
| 4 | `rgb_g_std` | 14.3694 | 96.2165 | 63.0103 | 10.1820 |
| 5 | `rgb_g_skew` | -3.7952 | 1.8257 | -0.0604 | 0.4401 |
| 6 | `rgb_b_mean` | 35.9525 | 220.5994 | 119.6343 | 26.4635 |
| 7 | `rgb_b_std` | 41.6148 | 123.4445 | 99.4267 | 9.7558 |
| 8 | `rgb_b_skew` | -2.6209 | 2.3135 | 0.0537 | 0.4203 |
| 9 | `hsv_h_mean` | 13.1436 | 98.9817 | 47.1794 | 14.7280 |
| 10 | `hsv_h_std` | 4.4815 | 62.9947 | 27.4960 | 9.5139 |
| 11 | `hsv_h_skew` | -2.3150 | 11.4106 | 0.8642 | 0.9112 |
| 12 | `hsv_s_mean` | 20.0712 | 208.9052 | 110.1322 | 27.5021 |
| 13 | `hsv_s_std` | 19.3011 | 122.5269 | 101.9084 | 15.4002 |
| 14 | `hsv_s_skew` | -1.8084 | 3.2023 | 0.1732 | 0.4476 |
| 15 | `hsv_v_mean` | 65.7378 | 242.3896 | 163.4818 | 26.6687 |
| 16 | `hsv_v_std` | 14.3446 | 100.1593 | 63.1900 | 10.6350 |
| 17 | `hsv_v_skew` | -3.4672 | 1.6006 | -0.0588 | 0.4413 |
| 18 | `lab_l_mean` | 55.9710 | 237.1807 | 162.3923 | 26.4821 |
| 19 | `lab_l_std` | 18.6096 | 97.1290 | 64.7080 | 10.7388 |
| 20 | `lab_l_skew` | -3.2590 | 1.7363 | -0.0815 | 0.4244 |
| 21 | `lab_a_mean` | 98.1167 | 134.6930 | 116.6173 | 4.3524 |
| 22 | `lab_a_std` | 2.8084 | 23.6271 | 11.3996 | 2.7263 |
| 23 | `lab_a_skew` | -3.0618 | 2.2059 | -0.1798 | 0.4595 |
| 24 | `lab_b_mean` | 120.3736 | 178.3191 | 147.5513 | 7.6886 |
| 25 | `lab_b_std` | 4.8132 | 38.7518 | 19.3951 | 4.7341 |
| 26 | `lab_b_skew` | -1.7136 | 3.2335 | 0.2330 | 0.4746 |
| 27 | `hsv_h_hist_bin_0` | 0.0000 | 0.0378 | 0.0079 | 0.0077 |
| 28 | `hsv_h_hist_bin_1` | 0.0000 | 0.0516 | 0.0099 | 0.0081 |
| 29 | `hsv_h_hist_bin_2` | 0.0000 | 0.0486 | 0.0245 | 0.0091 |
| 30 | `hsv_h_hist_bin_3` | 0.0000 | 0.0282 | 0.0027 | 0.0037 |
| 31 | `hsv_h_hist_bin_4` | 0.0000 | 0.0208 | 0.0022 | 0.0027 |
| 32 | `hsv_h_hist_bin_5` | 0.0000 | 0.0431 | 0.0042 | 0.0055 |
| 33 | `hsv_h_hist_bin_6` | 0.0000 | 0.0396 | 0.0031 | 0.0048 |
| 34 | `hsv_h_hist_bin_7` | 0.0000 | 0.0225 | 0.0006 | 0.0016 |
| 35 | `hsv_h_hist_bin_8` | 0.0000 | 0.0104 | 0.0001 | 0.0004 |
| 36 | `hsv_h_hist_bin_9` | 0.0000 | 0.0110 | 0.0003 | 0.0007 |
| 37 | `hsv_s_hist_bin_0` | 0.0000 | 0.0354 | 0.0175 | 0.0048 |
| 38 | `hsv_s_hist_bin_1` | 0.0001 | 0.0307 | 0.0017 | 0.0031 |
| 39 | `hsv_s_hist_bin_2` | 0.0000 | 0.0217 | 0.0006 | 0.0013 |
| 40 | `hsv_s_hist_bin_3` | 0.0000 | 0.0124 | 0.0007 | 0.0013 |
| 41 | `hsv_s_hist_bin_4` | 0.0000 | 0.0125 | 0.0008 | 0.0014 |
| 42 | `hsv_s_hist_bin_5` | 0.0000 | 0.0121 | 0.0012 | 0.0015 |
| 43 | `hsv_s_hist_bin_6` | 0.0000 | 0.0116 | 0.0015 | 0.0015 |
| 44 | `hsv_s_hist_bin_7` | 0.0000 | 0.0111 | 0.0018 | 0.0015 |
| 45 | `hsv_s_hist_bin_8` | 0.0000 | 0.0134 | 0.0030 | 0.0017 |
| 46 | `hsv_s_hist_bin_9` | 0.0000 | 0.0294 | 0.0102 | 0.0062 |
| 47 | `sobel_mag_mean` | 12.0742 | 75.5106 | 36.6277 | 7.8305 |
| 48 | `sobel_mag_std` | 29.9747 | 128.0594 | 84.7882 | 15.6291 |
| 49 | `sobel_mag_iqr` | 4.0000 | 97.9486 | 26.8936 | 9.6125 |
| 50 | `sobel_mag_max` | 320.0250 | 1062.9243 | 888.0343 | 154.7894 |
| 51 | `sobel_dx_mean` | -4.7014 | 4.7128 | -0.0086 | 1.5168 |
| 52 | `sobel_dy_mean` | -4.6442 | 4.8609 | -0.2254 | 1.7001 |
| 53 | `sobel_dx_std` | 17.3796 | 118.9810 | 67.1606 | 19.8731 |
| 54 | `sobel_dy_std` | 15.7730 | 116.1057 | 60.0426 | 17.8991 |
| 55 | `sobel_mag_p90` | 14.7648 | 231.1926 | 73.6433 | 22.0668 |

---

## 6. Fold-Wise StandardScaler Partitioning & Row Census

The 5-fold grouped cross-validation scheme from Step 4 ([`data/processed/fold_assignments.csv`](file:///d:/Cassava%20Research/cassava-early-disease-detection/data/processed/fold_assignments.csv)) was reused with zero modification.

### Strict Fold Census Table

| Fold (1-indexed) | Total Train Rows | Trainable Scaler Rows | Excluded Inconclusive Rows | Validation Rows | Transformed Features |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **Fold 1** | 6,144 | **6,141** | **3** | 1,541 | 56 |
| **Fold 2** | 6,221 | **6,218** | **3** | 1,464 | 56 |
| **Fold 3** | 6,134 | **6,131** | **3** | 1,551 | 56 |
| **Fold 4** | 6,125 | **6,125** | **0** (Plant 7 in Val) | 1,560 | 56 |
| **Fold 5** | 6,116 | **6,113** | **3** | 1,569 | 56 |

* **Total Validation Coverage**: $1541 + 1464 + 1551 + 1560 + 1569 = \mathbf{7,685}$ (every observation validated exactly once).

---

## 7. Plant-7 Inconclusive Samples Verification

> **The 3 inconclusive Plant-7 observations were never used to fit any image StandardScaler.**

* **Affected Observations**:
  * `1623917492929.jpg` (row index 5610)
  * `1623917512920.jpg` (row index 5611)
  * `1623917534250.jpg` (row index 5612)
* **Plant Group**: `screenhouse_v3_p7`
* **Status**: `conflict_status = 'inconclusive'`, `is_trainable = False`
* **Enforcement**:
  * In **Folds 1, 2, 3, and 5**: `screenhouse_v3_p7` belongs to the training partition. Prior to fitting `StandardScaler`, all 3 rows were strictly excluded (`train_fit_indices = train_indices where is_trainable == True`). Zero inconclusive rows contributed to mean or standard deviation calculations.
  * In **Fold 4**: `screenhouse_v3_p7` is assigned to the validation partition. All 6,125 training rows are trainable, and the 3 inconclusive rows remain in validation, transformed using the frozen training scaler.

---

## 8. Leakage Verification & Feature Statistics Verification

* **Zero Leakage**:
  $$\text{Scaler Fitting Rows} \cap \text{Validation Rows} = \emptyset \quad \forall \text{ fold} \in \{1, 2, 3, 4, 5\}$$
  Validation image statistics were **never** accessed during scaler fitting.
* **Training Transformed Features**:
  Calculated across the trainable training rows of each fold:
  - Fold 1: Max $|\mu| = 2.66 \times 10^{-6}$, Max $|\sigma - 1.0| = 6.79 \times 10^{-6}$
  - Fold 2: Max $|\mu| = 9.89 \times 10^{-7}$, Max $|\sigma - 1.0| = 8.52 \times 10^{-6}$
  - Fold 3: Max $|\mu| = 8.61 \times 10^{-7}$, Max $|\sigma - 1.0| = 8.34 \times 10^{-6}$
  - Fold 4: Max $|\mu| = 1.07 \times 10^{-6}$, Max $|\sigma - 1.0| = 7.87 \times 10^{-6}$
  - Fold 5: Max $|\mu| = 1.06 \times 10^{-6}$, Max $|\sigma - 1.0| = 1.00 \times 10^{-5}$
  All non-constant features have mean $\approx 0$ and standard deviation $\approx 1$.
* **Validation Transformed Features**:
  As expected under true out-of-distribution evaluation, validation features are transformed using the frozen training scaler. They are **not** forced to have mean 0 or std 1 (mean deviations range between 0.06 and 0.17, reflecting natural biological split variation without leakage).

---

## 9. Saved Artifacts Census

All artifacts are persisted in [`data/processed/image_features/`](file:///d:/Cassava%20Research/cassava-early-disease-detection/data/processed/image_features/) and mirrored in [`processed/image_features/`](file:///d:/Cassava%20Research/cassava-early-disease-detection/processed/image_features/):

```text
data/processed/image_features/
├── image_features_raw.npy              # Raw 56-D feature matrix (7685 × 56, float32)
├── image_features_metadata.csv         # Complete row-level metadata alignment (7685 rows)
├── feature_names.json                  # Ordered list of all 56 feature names
├── raw_feature_statistics.csv          # Min, max, mean, std per feature
├── image_features_fold_summary.csv     # Per-fold scaling census table
├── image_features_summary.json         # Numerical metrics summary
├── fold_1/
│   ├── scaler.pkl                     # Fitted StandardScaler (fit strictly on 6,141 rows)
│   ├── train_image_features.npy       # Scaled trainable training features (6141 × 56)
│   ├── val_image_features.npy         # Scaled validation features (1541 × 56)
│   ├── train_indices.npy              # Trainable fitting row indices (6,141 elements)
│   ├── val_indices.npy                # Validation row indices (1,541 elements)
│   └── metrics.json                   # Scaling properties and error bounds
├── fold_2/ ... (6,218 train fit, 1,464 val)
├── fold_3/ ... (6,131 train fit, 1,551 val)
├── fold_4/ ... (6,125 train fit, 1,560 val)
└── fold_5/ ... (6,113 train fit, 1,569 val)
```

---

## 10. Test Results

* **Dedicated Step 6 Test Suite** (`pytest -q tests/test_step6_image_features.py`):
  * **17 / 17 passed in 2.96s**.
  * Verified: exactly 7,685 images processed, exactly 56 features, raw matrix shape (7685, 56), zero missing images, zero NaN, zero Inf, exact row/index alignment, exact image-name alignment, 56 unique feature names, zero class/metadata leakage, exact Step-4 folds reused, independent fold scalers, zero validation leakage into scaler fitting, Plant-7 rows strictly excluded from scaler fitting, 56-D output dimensions, artifact reload integrity, deterministic extraction.
* **Full Repository Test Suite** (`pytest -q`):
  * **59 / 59 passed in 35.94s** across:
    * [`tests/test_pipeline.py`](file:///d:/Cassava%20Research/cassava-early-disease-detection/tests/test_pipeline.py): 8 passed
    * [`tests/test_step3_snv.py`](file:///d:/Cassava%20Research/cassava-early-disease-detection/tests/test_step3_snv.py): 11 passed
    * [`tests/test_step4_cv.py`](file:///d:/Cassava%20Research/cassava-early-disease-detection/tests/test_step4_cv.py): 11 passed
    * [`tests/test_step5_pls_da.py`](file:///d:/Cassava%20Research/cassava-early-disease-detection/tests/test_step5_pls_da.py): 12 passed
    * [`tests/test_step6_image_features.py`](file:///d:/Cassava%20Research/cassava-early-disease-detection/tests/test_step6_image_features.py): 17 passed

---

## 11. Final Required Checklist

1. **Were exactly 7,685 images processed?**  
   **YES.** All 7,685 images from the validated cohort were verified on disk and processed.
2. **Were exactly 56 features extracted per image?**  
   **YES.** Exactly 56 handcrafted descriptors (9 RGB + 9 HSV + 9 Lab + 20 Histograms + 9 Sobel textures).
3. **Is the raw matrix exactly `(7685, 56)`?**  
   **YES.** Shape verified: `(7685, 56)`.
4. **Are there zero NaN/Inf values?**  
   **YES.** Strictly 0 NaN and 0 Inf across raw and all fold-scaled arrays.
5. **Is row/image alignment 100% correct?**  
   **YES.** Zero mismatches across `row_index`, `image_name`, and metadata columns.
6. **Were the exact frozen Step-4 folds reused?**  
   **YES.** Loaded directly from `data/processed/fold_assignments.csv`.
7. **Was StandardScaler fitted separately inside each fold?**  
   **YES.** Five distinct `StandardScaler` instances fitted independently.
8. **Were validation images excluded from scaler fitting?**  
   **YES.** $\text{Fitting Rows} \cap \text{Validation Rows} = \emptyset$ in all 5 folds.
9. **Were all 3 inconclusive Plant-7 rows excluded from scaler fitting whenever they were in training?**  
   **YES.** Excluded in Folds 1, 2, 3, and 5 (`is_trainable == False`).
10. **Are all five fold-specific 56-D standardized representations saved?**  
    **YES.** Saved in `data/processed/image_features/fold_{1..5}/`.
11. **Did all Step-6 tests pass?**  
    **YES.** 17 / 17 passed in 2.96s.
12. **Did the full test suite pass?**  
    **YES.** 59 / 59 passed in 35.94s.
13. **Was execution stopped before Step 7?**  
    **YES.** No multimodal fusion, no Logistic Regression, no model training, and no performance tuning performed.
