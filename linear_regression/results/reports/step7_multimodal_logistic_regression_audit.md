# Step 7 Audit Report: Multimodal Early Fusion (76-D) + Multinomial Logistic Regression

**Project**: Cassava Early Disease Detection  
**Pipeline Stage**: Step 7 (Multimodal Early Fusion & Multinomial Logistic Regression Only)  
**Status**: **COMPLETED & VERIFIED (PASSED ALL INVARIANTS AFTER FINAL AUDIT REVISION)**  
**Working Dataset Cohort**: Exactly **7,685 paired observations** (100% matched Blue spectrum + Green spectrum + verified leaf image on disk).

---

## 1. Executive Summary & Objective

The objective of Step 7 is to integrate the validated spectral and visual branches into a unified multimodal representation and evaluate a fixed multinomial Logistic Regression baseline under strictly controlled, leakage-free 5-fold plant-grouped cross-validation:

$$\mathbf{x}_{\text{multimodal}} = \left[\mathbf{z}_{\text{spectral}} \in \mathbb{R}^{20} \;\Big|\; \mathbf{x}_{\text{image}} \in \mathbb{R}^{56}\right] \in \mathbb{R}^{76}$$

- **Spectral Input**: Step 5 fold-specific Partial Least Squares Discriminant Analysis (PLS-DA) representations ($K = 20$ components) fitted strictly inside each training fold without data leakage.
- **Image Input**: Step 6 fold-specific standardized handcrafted bio-visual descriptors (56 dimensions) scaled using independent fold-wise `StandardScaler` instances.
- **Multimodal Classifier**: Multinomial `LogisticRegression(max_iter=300, random_state=42)` with standard $L_2$ regularization.
- **Absolute Boundary**: No hyperparameter tuning, no feature selection, no deep learning embeddings, no temporal sequencing, and no model stacking were performed.

---

## 2. Dataset & Cross-Validation Scheme

All five folds were loaded directly from the frozen Step 4 assignments ([`data/processed/fold_assignments.csv`](file:///d:/Cassava%20Research/cassava-early-disease-detection/data/processed/fold_assignments.csv)):

* **Total Dataset Observations**: Exactly **7,685**.
* **Trainable Observations**: Exactly **7,682**.
* **Inconclusive Observations**: Exactly **3** (`screenhouse_v3_p7`, `is_trainable = False`).
* **Disease Classes**:
  - Class 1: Healthy (HLT) — 3,612 samples (47.00%)
  - Class 2: Cassava Brown Streak Disease (CBSD) — 1,939 samples (25.23%)
  - Class 3: Cassava Mosaic Disease (CMD) — 2,134 samples (27.77%)
* **Biological Grouping**: 59 unique physical macro plant groups (`source_experiment + variety + plant`).
* **Cross-Validation Invariant**:
  $$\text{Train Plant Groups} \cap \text{Validation Plant Groups} = \emptyset \quad \forall \text{ fold} \in \{1, 2, 3, 4, 5\}$$

---

## 3. Multimodal Early Fusion Procedure

For each fold $f \in \{1, 2, 3, 4, 5\}$:
1. Exact row indices (`train_indices.npy` and `val_indices.npy`) were loaded from `data/processed/pls_da/fold_{f}` and `data/processed/image_features/fold_{f}`. Programmatic assertions verified 100% exact equality:
   $$\text{indices}_{\text{PLS}} \equiv \text{indices}_{\text{IMG}}$$
2. Representations were concatenated horizontally:
   $$\mathbf{X}_{\text{train\_fused}} = \left[\mathbf{X}_{\text{train\_pls}} \in \mathbb{R}^{N_{\text{train\_fit}} \times 20} \;\Big|\; \mathbf{X}_{\text{train\_img}} \in \mathbb{R}^{N_{\text{train\_fit}} \times 56}\right] \in \mathbb{R}^{N_{\text{train\_fit}} \times 76}$$
   $$\mathbf{X}_{\text{val\_fused}} = \left[\mathbf{X}_{\text{val\_pls}} \in \mathbb{R}^{N_{\text{val}} \times 20} \;\Big|\; \mathbf{X}_{\text{val\_img}} \in \mathbb{R}^{N_{\text{val}} \times 56}\right] \in \mathbb{R}^{N_{\text{val}} \times 76}$$
3. Missing values check: strictly **0 NaN** and **0 Inf** in both fused matrices.

---

## 4. Plant-7 Inconclusive Samples Handling

> **The 3 inconclusive Plant-7 observations were present in the training partition for Folds 1, 2, 3 and 5, but were excluded before Logistic Regression fitting. They were therefore never used in model optimization. In Fold 4 they remained in validation for audit coverage.**

* **Affected Observations**: `1623917492929.jpg`, `1623917512920.jpg`, `1623917534250.jpg` (row indices 5610, 5611, 5612).
* **Plant Group**: `screenhouse_v3_p7` (`is_trainable = False`).
* **Enforcement**:
  - In **Folds 1, 2, 3, and 5**: `screenhouse_v3_p7` is assigned to the training partition. All 3 rows were strictly excluded before model fitting ($N_{\text{train\_fit}}$ = 6,141, 6,218, 6,131, 6,113). Zero inconclusive rows entered optimization loss.
  - In **Fold 4**: `screenhouse_v3_p7` is assigned to the validation partition ($N_{\text{val}} = 1,560$). All 6,125 training rows are trainable ($N_{\text{train\_fit}} = 6,125$). The 3 inconclusive rows were retained in validation for complete audit coverage.

---

## 5. Fold Census & Multimodal Validation Performance

### Five-Fold Multimodal Validation Performance Table

| Fold | Total Train Partition Rows | Trainable Fit Rows | Excluded Inconc | Val Rows | Inconc in Val | Accuracy | Overall Macro F1 | Early-Stage Macro F1 | Early-Stage Accuracy | Fit Time (s) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Fold 1** | 6,144 | **6,141** | **3** | 1,541 | 0 | 0.7956 | 0.7734 | 0.7656 | 0.8062 | 0.52s |
| **Fold 2** | 6,221 | **6,218** | **3** | 1,464 | 0 | 0.8313 | 0.8151 | 0.7812 | 0.8262 | 0.64s |
| **Fold 3** | 6,134 | **6,131** | **3** | 1,551 | 0 | 0.8337 | 0.8159 | 0.7850 | 0.8372 | 0.49s |
| **Fold 4** | 6,125 | **6,125** | **0** | 1,560 | 3 | 0.8455 | 0.8303 | 0.8013 | 0.8433 | 0.47s |
| **Fold 5** | 6,116 | **6,113** | **3** | 1,569 | 0 | 0.8477 | 0.8308 | 0.8214 | 0.8530 | 0.63s |
| **Mean ± SD (Sample)** | — | — | — | **7,685** | **3** | **0.8307 ± 0.0209** | **0.8131 ± 0.0234** | **0.7909 ± 0.0213** | **0.8332 ± 0.0182** | **0.55s** |
| **Mean ± SD (Population)** | — | — | — | **7,685** | **3** | **0.8307 ± 0.0187** | **0.8131 ± 0.0210** | **0.7909 ± 0.0190** | **0.8332 ± 0.0163** | **0.55s** |

*(Note on Fold 4 Trainable Subset: When evaluated strictly on the 1,557 trainable validation rows excluding the 3 inconclusive Plant-7 rows, Fold 4 accuracy is 0.8452 and Macro F1 is 0.8302).*

---

## 6. Training vs Validation Generalization Assessment

To rigorously test model behavior and evaluate generalization, the exact training datasets ($N_{\text{train\_fit}}$) used during fitting were evaluated through the frozen fold models:

### Fold-by-Fold Training vs Validation Comparison Table

| Fold | Train Rows | Train Accuracy | Train Macro F1 | Val Rows | Val Accuracy | Val Macro F1 | Macro-F1 Gap ($\text{Train} - \text{Val}$) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Fold 1** | 6,141 | 0.8992 | 0.8879 | 1,541 | 0.7956 | 0.7734 | **+0.1145** (+11.45%) |
| **Fold 2** | 6,218 | 0.8918 | 0.8806 | 1,464 | 0.8313 | 0.8151 | **+0.0655** (+6.55%) |
| **Fold 3** | 6,131 | 0.8893 | 0.8782 | 1,551 | 0.8337 | 0.8159 | **+0.0623** (+6.23%) |
| **Fold 4** | 6,125 | 0.8914 | 0.8791 | 1,560 | 0.8455 | 0.8303 | **+0.0488** (+4.88%) |
| **Fold 5** | 6,113 | 0.8852 | 0.8738 | 1,569 | 0.8477 | 0.8308 | **+0.0429** (+4.29%) |
| **Mean ± SD (Sample)** | — | **0.8914 ± 0.0051** | **0.8799 ± 0.0051** | — | **0.8307 ± 0.0209** | **0.8131 ± 0.0234** | **+0.0668 ± 0.0283** |
| **Mean ± SD (Population)** | — | **0.8914 ± 0.0046** | **0.8799 ± 0.0046** | — | **0.8307 ± 0.0187** | **0.8131 ± 0.0210** | **+0.0668 ± 0.0253** |

* **Minimum Fold Gap**: **+0.0429** (+4.29% in Fold 5).
* **Maximum Fold Gap**: **+0.1145** (+11.45% in Fold 1).

### Per-Class Training vs Validation Breakdown

| Class | Train F1 (Mean ± SD) | Validation F1 (Mean ± SD) | Generalization Gap |
| :---: | :---: | :---: | :---: |
| **Class 1: Healthy (HLT)** | 0.9374 ± 0.0055 | 0.9012 ± 0.0159 | +0.0362 (+3.62%) |
| **Class 2: CBSD** | 0.8750 ± 0.0045 | 0.8041 ± 0.0202 | +0.0709 (+7.09%) |
| **Class 3: CMD** | 0.8273 ± 0.0084 | 0.7340 ± 0.0377 | +0.0933 (+9.33%) |

### Generalization Assessment & Overfitting Reassessment
**Verdict**: **Generalization gap observed; no evidence of problematic overfitting**.

- **Scientific Evaluation**:
  > **Generalization Assessment:** A measurable training–validation Macro F1 gap was observed (0.0668 on average), indicating that performance on held-out plant groups is lower than performance on the corresponding training data. However, this gap alone does not establish problematic overfitting. Training and validation performance are reasonably stable across folds, and no leakage or validation-driven tuning was identified. Therefore, the present experiment provides evidence of a generalization gap but does not justify labeling the model as definitively overfit.
- **Fold 1 Observation**: Fold 1 shows the largest training–validation gap (+0.1145) and the lowest validation Macro F1 (0.7734). The present analysis does not establish a specific causal reason for this fold-level difference.
- **Model Regularization Context**: The observed training–validation difference represents a measurable generalization gap in the fixed $L_2$-regularized Logistic Regression model.

---

## 7. Confusion Matrices (Rows = True Class, Columns = Predicted Class)

Class 1 = HLT, Class 2 = CBSD, Class 3 = CMD. (All matrices mathematically verified to sum exactly to validation $N$):

### Fold 1 ($N = 1,541$, $\sum = 1,541$)
```text
           Pred HLT  Pred CBSD  Pred CMD
True HLT      648        22         54
True CBSD      29       307         73
True CMD       81        56        271
```

### Fold 2 ($N = 1,464$, $\sum = 1,464$)
```text
           Pred HLT  Pred CBSD  Pred CMD
True HLT      609        14         64
True CBSD      17       307         44
True CMD       35        73        301
```

### Fold 3 ($N = 1,551$, $\sum = 1,551$)
```text
           Pred HLT  Pred CBSD  Pred CMD
True HLT      663        14         57
True CBSD      21       320         52
True CMD       50        64        310
```

### Fold 4 ($N = 1,560$, $\sum = 1,560$)
```text
           Pred HLT  Pred CBSD  Pred CMD
True HLT      666        17         49
True CBSD       8       324         49
True CMD       57        61        329
```

### Fold 5 ($N = 1,569$, $\sum = 1,569$)
```text
           Pred HLT  Pred CBSD  Pred CMD
True HLT      678        20         37
True CBSD      18       309         61
True CMD       52        51        343
```

---

## 8. Per-Class Diagnostic Performance & Exact Metric Definitions

| Class | Precision (Mean ± SD) | Recall / Sensitivity (Mean ± SD) | Specificity (Mean ± SD) | F1-Score (Mean ± SD) |
| :---: | :---: | :---: | :---: | :---: |
| **Class 1: Healthy (HLT)** | **0.8994 ± 0.0266** | **0.9034 ± 0.0140** | **0.9098 ± 0.0260** | **0.9012 ± 0.0159** |
| **Class 2: CBSD** | **0.7999 ± 0.0130** | **0.8092 ± 0.0376** | **0.9490 ± 0.0051** | **0.8041 ± 0.0202** |
| **Class 3: CMD** | **0.7410 ± 0.0384** | **0.7273 ± 0.0386** | **0.8973 ± 0.0163** | **0.7340 ± 0.0377** |

*(Note on terminology: Precision $\frac{TP}{TP+FP}$ is mathematically distinct from Specificity $\frac{TN}{TN+FP}$. Both are calculated and reported separately above. Standard deviations reported as sample SD, $N-1$).*

- **Healthy leaves achieved approximately 90.3% recall, 91.0% specificity, and 90.1% F1 across folds.**
- **CBSD** achieves solid diagnostic performance (>80.4% F1 and 94.9% specificity).
- **CMD** exhibits the lowest recall (72.7%), reflecting classification confusion with both CBSD and HLT in the early-stage cohorts.

---

## 9. Baseline Comparison & Historical Context

To properly contextualize the multimodal fusion model, all three branches were evaluated under the exact current frozen Step 4 folds using identical multinomial Logistic Regression classifiers, and are compared alongside the earlier pre-Step-4 historical benchmark:

| Setup / Experiment | Representation Branch | Input Dim | Accuracy (Mean ± SD) | Overall Macro F1 (Mean ± SD) | Early-Stage Macro F1 (Mean ± SD) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Current Frozen-Fold Evaluation (Step 7)** | **Spectral-Only (PLS-DA 20 + LR)** | 20 | **0.8317 ± 0.0189** | **0.8141 ± 0.0214** | **0.7942 ± 0.0215** |
| | **Image-Only (56 Handcrafted + LR)** | 56 | **0.5135 ± 0.0083** | **0.4419 ± 0.0136** | **0.4169 ± 0.0202** |
| | **Multimodal Fusion (76-D + LR)** | **76** | **0.8307 ± 0.0187** | **0.8131 ± 0.0210** | **0.7909 ± 0.0190** |
| *Historical Reference Benchmark (Pre-Step-4)* | *Spectral-Only (PLS-DA 20 + LR)* | 20 | — | *0.8117 ± 0.0073* | *0.7946 ± 0.0137* |
| | *Image-Only (56 Handcrafted + LR)* | 56 | — | *0.4387 ± 0.0103* | *0.4140 ± 0.0188* |
| | *Multimodal Fusion (76-D + LR)* | 76 | — | *0.8160 ± 0.0062* | *0.7986 ± 0.0136* |

*(Note on Comparability: The historical benchmark was conducted prior to the physical plant census reconciliation and used a slightly different cross-validation grouping setup. The current frozen-fold baselines supersede the historical benchmark for apples-to-apples evaluation under the final 59-group frozen splits).*

### Scientific Analysis:
1. **Spectral Predictive Contribution**: Point spectroscopy accounts for the vast majority of diagnostic performance ($0.8141$ Macro F1) in this baseline comparison.
2. **Limited Predictive Information in Handcrafted Imagery**: The relatively weak image-only performance ($0.4419$ Macro F1) indicates that the selected handcrafted visual descriptors provide limited predictive information for the early-stage classification task in this dataset.
3. **Parity of Naive Early Fusion**: The multimodal model performs very similarly to the spectral-only model ($0.8131$ vs $0.8141$ Macro F1), indicating that the handcrafted image branch provides limited additional predictive benefit under this fixed linear fusion setup.

---

## 10. Audit of Validation-Driven Model Selection

An inspection of the repository history and pre-registered configurations verified:
- **PLS Component Count ($K = 20$)**: Pre-determined and locked in Step 5 before Step 7 execution.
- **Image Feature Count ($D = 56$)**: Pre-determined and locked in Step 6 before Step 7 execution.
- **Logistic Regression Hyperparameters**: Fixed (`max_iter=300`, `random_state=42`, default $C=1.0$) prior to cross-validation.
- **Fold Assignments**: Frozen in Step 4 (`fold_assignments.csv`).
- **Zero Optimization on Validation Results**: No C-regularization tuning, feature selection, threshold shifting, or architecture alterations were performed in response to validation scores.

---

## 11. Strict Leakage Checks

All strict leakage safeguards were verified programmatically:
1. **Zero Partition Overlap**:
   $$\text{Train Rows} \cap \text{Validation Rows} = \emptyset \quad \forall \text{ fold}$$
   $$\text{Train Plant Groups} \cap \text{Validation Plant Groups} = \emptyset \quad \forall \text{ fold}$$
2. **Spectral Isolation**: Validation observations never influenced Step 5 PLS-DA fitting.
3. **Image Scaler Isolation**: Validation observations never influenced Step 6 `StandardScaler` fitting.
4. **Classifier Isolation**: Logistic Regression was trained strictly on $N_{\text{train\_fit}}$ rows, with validation sets evaluated strictly in out-of-sample forward passes.
5. **Plant-7 Isolation**: The 3 inconclusive Plant-7 observations were present in the training partition for Folds 1, 2, 3 and 5, but were excluded before Logistic Regression fitting. They were therefore never used in model optimization. In Fold 4 they remained in validation for audit coverage.
6. **Determinism**: Re-running prediction on saved models produces identical predictions and probabilities to machine precision ($0.000000$).

---

## 12. Persisted Artifacts Census

Saved in [`data/processed/multimodal/`](file:///d:/Cassava%20Research/cassava-early-disease-detection/data/processed/multimodal/) and mirrored in [`processed/multimodal/`](file:///d:/Cassava%20Research/cassava-early-disease-detection/processed/multimodal/):

```text
data/processed/multimodal/
├── multimodal_fold_summary.csv        # Detailed per-fold metrics and confusion matrices
├── multimodal_summary.json             # Aggregate metrics (mean ± SD) and baseline comparisons
├── fold_1/
│   ├── model.pkl                      # Fitted Multinomial LogisticRegression model
│   ├── fused_train.npy                # 76-D fused training features (6141 × 76, float32)
│   ├── fused_val.npy                  # 76-D fused validation features (1541 × 76, float32)
│   ├── train_indices.npy              # Exact training row indices (length 6,141)
│   ├── val_indices.npy                # Exact validation row indices (length 1,541)
│   ├── predictions.npy                # Predicted class labels (length 1,541)
│   ├── probabilities.npy              # Predicted class probabilities (1541 × 3, float32)
│   └── metrics.json                   # Numerical metrics and classification report
├── fold_2/ ... (6,218 train fit, 1,464 val)
├── fold_3/ ... (6,131 train fit, 1,551 val)
├── fold_4/ ... (6,125 train fit, 1,560 val, 3 inconclusive in val)
└── fold_5/ ... (6,113 train fit, 1,569 val)
```

---

## 13. Test Results

* **Dedicated Step 7 Test Suite** (`pytest -q tests/test_step7_multimodal.py`):
  * **18 / 18 passed in 3.96s**.
* **Full Repository Test Suite** (`pytest -q`):
  * **77 / 77 passed in 35.29s** across all pipeline stages.

---

## 14. Final Audit Verdict & Checklist

### Final Audit Verdicts:
- **A. Implementation status**: **PASS** (Strict 76-D fusion, frozen folds, zero data loss).
- **B. Leakage status**: **PASS** (0% row overlap, 0% plant group overlap, frozen preprocessing).
- **C. Overfitting status**: **Generalization gap observed (mean gap 0.0668); no evidence of problematic overfitting**.
- **D. Metric correctness**: **PASS** (Mathematically verified against confusion matrices; population and sample SD explicitly labeled).
- **E. Scientific wording**: **PASS** (Plant-7 partition description corrected, precision vs specificity distinguished, unsupported claims removed).
- **F. Baseline comparability**: **Comparable** (Current frozen-fold baselines supersede historical benchmark; both documented).
- **G. Can the project proceed to the next step?**: **YES** (The fixed Tier-1 multimodal baseline is fully audited, verified, and scientifically defensible).

---

### Final Checklist:
- [x] **7,685 observations preserved**: Verified (0 row drops).
- [x] **59 plant groups preserved**: Verified.
- [x] **Frozen Step 4 folds reused**: Verified.
- [x] **Step 5 PLS features reused without refitting**: Verified.
- [x] **Step 6 image features reused without global rescaling**: Verified.
- [x] **20 + 56 = 76 features**: Verified.
- [x] **Exact row alignment verified**: Verified (`indices_pls == indices_img`).
- [x] **Plant-7 excluded from all model-fitting datasets**: Verified.
- [x] **No validation leakage**: Verified ($\text{Train} \cap \text{Val} = \emptyset$).
- [x] **Fixed Logistic Regression configuration**: Verified (`max_iter=300`, `random_state=42`).
- [x] **No hyperparameter tuning**: Verified.
- [x] **Five-fold predictions generated**: Verified.
- [x] **Probabilities generated**: Verified (3-class matrices).
- [x] **Overall Macro F1 calculated**: Verified ($0.8131 \pm 0.0210$ pop / $0.8131 \pm 0.0234$ sample).
- [x] **Early-Stage Macro F1 calculated**: Verified ($0.7909 \pm 0.0190$ pop / $0.7909 \pm 0.0213$ sample).
- [x] **Training vs Validation Macro F1 gap calculated**: Verified ($+0.0668 \pm 0.0283$ sample / $+0.0668 \pm 0.0253$ pop).
- [x] **Confusion matrices verified**: Verified for all 5 folds (sum to validation $N$).
- [x] **Dedicated tests pass**: 18 / 18 passed.
- [x] **Full test suite passes**: 77 / 77 passed.
- [x] **Audit report updated**: [`reports/step7_multimodal_logistic_regression_audit.md`](file:///d:/Cassava%20Research/cassava-early-disease-detection/reports/step7_multimodal_logistic_regression_audit.md).
