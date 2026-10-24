# Final Tier-1 Results Consolidation & Independent Verification Audit

**Project**: Cassava Early Disease Detection  
**Pipeline Stage**: Tier-1 Multimodal Baseline (Final Independent Verification & Results Consolidation)  
**Status**: **VERIFIED & CONSOLIDATED (PASS)**  
**Working Dataset Cohort**: Exactly **7,685 paired observations** (100% matched Blue spectrum + Green spectrum + verified leaf image on disk).

---

## 1. Dataset Summary

The audited dataset comprises exactly **7,685 paired biological observations** collected across controlled screenhouse and field experiments:
- **Total Dataset Observations**: Exactly **7,685**.
- **Trainable Observations**: Exactly **7,682** (`is_trainable = True`).
- **Inconclusive Audit Observations**: Exactly **3** (`screenhouse_v3_p7`, `is_trainable = False`).
- **Physical Plant Entities**: 59 unique macro physical plant groups (`source_experiment + variety + plant`).
- **Disease Class Distribution**:
  - **Class 1: Healthy (HLT)** — 3,612 observations (47.00%)
  - **Class 2: Cassava Brown Streak Disease (CBSD)** — 1,939 observations (25.23%)
  - **Class 3: Cassava Mosaic Disease (CMD)** — 2,134 observations (27.77%)
- **Feature Space**: Exactly **76 fused continuous features**:
  - 20 Partial Least Squares Discriminant Analysis (PLS-DA) latent components derived from 7,296 Standard Normal Variate (SNV) spectral channels (3,648 Blue + 3,648 Green).
  - 56 handcrafted bio-visual image descriptors standardized fold-wise using independent `StandardScaler` instances.

---

## 2. Frozen Cross-Validation Scheme

The evaluation strictly reuses the frozen 5-fold cross-validation scheme established in Step 4 ([`data/processed/fold_assignments.csv`](file:///d:/Cassava%20Research/cassava-early-disease-detection/data/processed/fold_assignments.csv)):
- **Splitter**: `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`.
- **Grouping Key**: Macro physical plant entity (`plant_group`).
- **Plant Group Invariant**:
  $$\text{Train Plant Groups} \cap \text{Validation Plant Groups} = \emptyset \quad \forall \text{ fold} \in \{1, 2, 3, 4, 5\}$$
- **Fold Censuses**:
  - **Fold 1**: 47 train groups (6,141 fit rows), 12 validation groups (1,541 val rows).
  - **Fold 2**: 48 train groups (6,218 fit rows), 11 validation groups (1,464 val rows).
  - **Fold 3**: 47 train groups (6,131 fit rows), 12 validation groups (1,551 val rows).
  - **Fold 4**: 47 train groups (6,125 fit rows), 12 validation groups (1,560 val rows, including 3 inconclusive Plant-7 rows).
  - **Fold 5**: 47 train groups (6,113 fit rows), 12 validation groups (1,569 val rows).

---

## 3. Fixed Model Configuration

- **Classifier Architecture**: Multinomial `LogisticRegression(max_iter=300, random_state=42)` with standard $L_2$ regularization penalty (default $C=1.0$).
- **Solver**: L-BFGS multi-class solver.
- **Constraints Maintained**: Zero hyperparameter optimization, zero validation-driven feature selection, zero threshold shifts, and zero sample pruning.

---

## 4. Independent Prediction Verification

For all 5 folds, predictions and class probabilities were independently recomputed by reloading the serialized model artifacts (`model.pkl`) and validation feature matrices (`fused_val.npy`):

| Fold | Validation Observations | Saved vs Recomputed Prediction Mismatches | Max Absolute Probability Difference | Verification Status |
| :---: | :---: | :---: | :---: | :---: |
| **Fold 1** | 1,541 | **0** | $2.98 \times 10^{-8}$ | **PASS** |
| **Fold 2** | 1,464 | **0** | $2.98 \times 10^{-8}$ | **PASS** |
| **Fold 3** | 1,551 | **0** | $2.98 \times 10^{-8}$ | **PASS** |
| **Fold 4** | 1,560 | **0** | $2.98 \times 10^{-8}$ | **PASS** |
| **Fold 5** | 1,569 | **0** | $2.98 \times 10^{-8}$ | **PASS** |
| **Total** | **7,685** | **0** | **$2.98 \times 10^{-8}$** | **PASS** |

*Note: The maximum probability difference ($2.98 \times 10^{-8}$) represents machine-precision rounding between single-precision float32 stored arrays and double-precision float64 scikit-learn probability computations.*

---

## 5. Probability Integrity Audit

- **Matrix Dimension**: Strictly $(N_{\text{val}}, 3)$ per fold; strictly $(7685, 3)$ in aggregate out-of-fold matrix.
- **Finite Values**: 100% of values are finite; strictly 0 NaN and 0 Inf.
- **Range Invariant**: All probabilities lie strictly within $[0.0, 1.0]$.
- **Row Stochasticity**: Every row sums to $1.0$ within machine precision ($\max |\sum p_i - 1| \le 1.19 \times 10^{-7}$).
- **Argmax Agreement**: For 100% of observations ($7,685 / 7,685$), $\text{argmax}_{c}(P(Y=c|\mathbf{x}))$ strictly matches the predicted discrete class label.
- **Class Column Alignment**: Column 0 = Class 1 (HLT), Column 1 = Class 2 (CBSD), Column 2 = Class 3 (CMD).

---

## 6. Confusion Matrices

### Fold-Level Confusion Matrices (Rows = True Class, Columns = Predicted Class)

#### Fold 1 ($N = 1,541$, $\sum = 1,541$)
```text
           Pred HLT  Pred CBSD  Pred CMD
True HLT      648        22         54
True CBSD      29       307         73
True CMD       81        56        271
```

#### Fold 2 ($N = 1,464$, $\sum = 1,464$)
```text
           Pred HLT  Pred CBSD  Pred CMD
True HLT      609        14         64
True CBSD      17       307         44
True CMD       35        73        301
```

#### Fold 3 ($N = 1,551$, $\sum = 1,551$)
```text
           Pred HLT  Pred CBSD  Pred CMD
True HLT      663        14         57
True CBSD      21       320         52
True CMD       50        64        310
```

#### Fold 4 ($N = 1,560$, $\sum = 1,560$)
```text
           Pred HLT  Pred CBSD  Pred CMD
True HLT      666        17         49
True CBSD       8       324         49
True CMD       57        61        329
```

#### Fold 5 ($N = 1,569$, $\sum = 1,569$)
```text
           Pred HLT  Pred CBSD  Pred CMD
True HLT      678        20         37
True CBSD      18       309         61
True CMD       52        51        343
```

### Aggregate Out-of-Fold Confusion Matrix ($N = 7,685$, $\sum = 7,685$)
*(Constructed by pooling out-of-fold validation predictions across all 5 folds. Clearly labeled as out-of-fold validation aggregation, not an independent prospective test cohort).*

```text
           Pred HLT  Pred CBSD  Pred CMD    Total True
True HLT     3,264        87        261        3,612
True CBSD       93     1,567        279        1,939
True CMD       275       305      1,554        2,134
Total Pred   3,632     1,959      2,094        7,685
```

---

## 7. Out-of-Fold Overall Performance Metrics

Both population standard deviation ($\sigma_N$, ddof=0) and sample standard deviation ($s_{N-1}$, ddof=1) are reported:

| Metric | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 | Mean ± Pop SD | Mean ± Sample SD |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Accuracy** | 0.7956 | 0.8313 | 0.8337 | 0.8455 | 0.8477 | **0.8307 ± 0.0187** | **0.8307 ± 0.0209** |
| **Macro Precision** | 0.7777 | 0.8122 | 0.8157 | 0.8292 | 0.8325 | **0.8134 ± 0.0195** | **0.8134 ± 0.0218** |
| **Macro Recall** | 0.7700 | 0.8189 | 0.8162 | 0.8321 | 0.8293 | **0.8133 ± 0.0229** | **0.8133 ± 0.0256** |
| **Overall Macro F1** | 0.7734 | 0.8151 | 0.8159 | 0.8303 | 0.8308 | **0.8131 ± 0.0210** | **0.8131 ± 0.0234** |
| **Trainable Subset Acc** | 0.7956 | 0.8313 | 0.8337 | 0.8452 | 0.8477 | **0.8307 ± 0.0186** | **0.8307 ± 0.0208** |
| **Trainable Subset F1** | 0.7734 | 0.8151 | 0.8159 | 0.8302 | 0.8308 | **0.8131 ± 0.0209** | **0.8131 ± 0.0234** |

---

## 8. Early-Stage Evaluation Subset

- **Locked Operational Definition**:
  $$\text{early\_stage} = (\text{class} == 1) \lor (\text{class} \in \{2, 3\} \land \text{expert\_score} == 1.0)$$
- **Total Early-Stage Evaluation Observations**: Exactly **6,281 / 7,685** (81.73% of total dataset).
  - Healthy Controls (Class 1): 3,612 observations.
  - Pathogen-Inoculated Asymptomatic CBSD (Class 2, score 1.0): 1,102 observations.
  - Pathogen-Inoculated Asymptomatic CMD (Class 3, score 1.0): 1,567 observations.
- *Methodological Scope*: The `expert_score == 1.0` condition reflects visual symptom absence at inspection; it serves as a defined evaluation proxy and is not biological proof of systemic viral titer or replication dynamics.

### Early-Stage Performance Breakdown

| Fold | Early Samples ($N$) | Early Accuracy | Early Macro F1 |
| :---: | :---: | :---: | :---: |
| **Fold 1** | 1,316 | 0.8062 | 0.7656 |
| **Fold 2** | 1,162 | 0.8262 | 0.7812 |
| **Fold 3** | 1,198 | 0.8372 | 0.7850 |
| **Fold 4** | 1,251 | 0.8433 | 0.8013 |
| **Fold 5** | 1,354 | 0.8530 | 0.8214 |
| **Mean ± Pop SD** | — | **0.8332 ± 0.0161** | **0.7909 ± 0.0190** |
| **Mean ± Sample SD** | — | **0.8332 ± 0.0179** | **0.7909 ± 0.0213** |

---

## 9. Per-Class Diagnostic Metrics

Precision $\frac{TP}{TP+FP}$, Recall $\frac{TP}{TP+FN}$, Specificity $\frac{TN}{TN+FP}$, and F1 $\frac{2 \cdot P \cdot R}{P + R}$ are mathematically distinct and independently computed:

| Class | Support | Precision (Mean ± Pop SD) | Recall (Mean ± Pop SD) | Specificity (Mean ± Pop SD) | F1-Score (Mean ± Pop SD) | Aggregate OOF F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Class 1: Healthy (HLT)** | 3,612 | **0.8994 ± 0.0231** | **0.9034 ± 0.0123** | **0.9098 ± 0.0233** | **0.9012 ± 0.0140** | **0.9012** |
| **Class 2: CBSD** | 1,939 | **0.7999 ± 0.0115** | **0.8092 ± 0.0345** | **0.9316 ± 0.0063** | **0.8041 ± 0.0175** | **0.8040** |
| **Class 3: CMD** | 2,134 | **0.7410 ± 0.0342** | **0.7273 ± 0.0343** | **0.9027 ± 0.0093** | **0.7340 ± 0.0338** | **0.7351** |

*(Sample SD values: HLT Precision $\pm 0.0258$, Recall $\pm 0.0138$, Specificity $\pm 0.0260$, F1 $\pm 0.0157$; CBSD Precision $\pm 0.0129$, Recall $\pm 0.0386$, Specificity $\pm 0.0070$, F1 $\pm 0.0195$; CMD Precision $\pm 0.0383$, Recall $\pm 0.0384$, Specificity $\pm 0.0104$, F1 $\pm 0.0378$).*

---

## 10. Training vs Validation Generalization Assessment

To evaluate whether the model exhibits problematic overfitting, identical forward evaluations were performed on the training datasets ($N_{\text{train\_fit}}$):

| Fold | Train Rows | Train Accuracy | Train Macro F1 | Val Rows | Val Accuracy | Val Macro F1 | Macro F1 Gap ($\text{Train} - \text{Val}$) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Fold 1** | 6,141 | 0.8992 | 0.8879 | 1,541 | 0.7956 | 0.7734 | **+0.1145** (+11.45%) |
| **Fold 2** | 6,218 | 0.8918 | 0.8806 | 1,464 | 0.8313 | 0.8151 | **+0.0655** (+6.55%) |
| **Fold 3** | 6,131 | 0.8893 | 0.8782 | 1,551 | 0.8337 | 0.8159 | **+0.0623** (+6.23%) |
| **Fold 4** | 6,125 | 0.8914 | 0.8791 | 1,560 | 0.8455 | 0.8303 | **+0.0488** (+4.88%) |
| **Fold 5** | 6,113 | 0.8852 | 0.8738 | 1,569 | 0.8477 | 0.8308 | **+0.0429** (+4.29%) |
| **Mean ± Pop SD** | — | **0.8914 ± 0.0046** | **0.8799 ± 0.0046** | — | **0.8307 ± 0.0187** | **0.8131 ± 0.0210** | **+0.0668 ± 0.0253** |
| **Mean ± Sample SD** | — | **0.8914 ± 0.0051** | **0.8799 ± 0.0051** | — | **0.8307 ± 0.0209** | **0.8131 ± 0.0234** | **+0.0668 ± 0.0282** |

### Approved Scientific Verdict:
> **Generalization gap observed; no evidence of problematic overfitting.**

- **Empirical Interpretation**:
  - The model displays a consistent, measurable training–validation generalization gap ($+0.0668$ on average).
  - Training Macro F1 is remarkably stable across all folds ($0.8799 \pm 0.0046$), and out-of-fold validation Macro F1 is also stable ($0.8131 \pm 0.0210$).
  - Fold 1 shows the largest training–validation gap (+0.1145) and the lowest validation Macro F1. The present analysis does not establish a specific causal reason for this fold-level difference.
  - The observed difference represents a standard generalization gap under plant-grouped cross-validation; the available evidence does not justify labeling the model as definitively overfit.

---

## 11. Baseline Model Comparison

To provide an apples-to-apples benchmark, all three modality configurations were evaluated on the current frozen Step 4 folds using identical multinomial Logistic Regression classifiers:

| Representation Branch | Input Dim | Accuracy (Mean ± Pop SD) | Overall Macro F1 (Mean ± Pop SD) | Early-Stage Macro F1 (Mean ± Pop SD) | Historical Reference Benchmark (Pre-Step-4) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Spectral-Only (PLS-DA 20 + LR)** | 20 | **0.8317 ± 0.0189** | **0.8141 ± 0.0214** | **0.7942 ± 0.0215** | *0.8117 ± 0.0073* |
| **Image-Only (56 Handcrafted + LR)** | 56 | **0.5135 ± 0.0083** | **0.4419 ± 0.0136** | **0.4169 ± 0.0202** | *0.4387 ± 0.0103* |
| **Multimodal Fusion (76-D + LR)** | **76** | **0.8307 ± 0.0187** | **0.8131 ± 0.0210** | **0.7909 ± 0.0190** | *0.8160 ± 0.0062* |

### Scientific Findings:
1. **Spectral-Multimodal Parity**: The multimodal baseline performs very similarly to the spectral-only baseline under the current frozen-fold evaluation ($0.8131$ vs $0.8141$ Macro F1).
2. **Visual Feature Information**: Handcrafted image descriptors alone provide substantially weaker predictive performance ($0.4419$ Macro F1), indicating that the selected visual descriptors provide limited predictive information for early-stage classification in this dataset.
3. **No Incremental Gain**: Early concatenation of handcrafted image features with spectral PLS-DA features does not yield a material performance improvement over spectral-only in this fixed linear setup.

---

## 12. Strict Leakage Verification

All strict leakage safeguards passed 100%:
- **Validation Row Independence**: $\text{Train Rows} \cap \text{Validation Rows} = \emptyset$ for all folds.
- **Biometric Plant Group Isolation**: $\text{Train Plant Groups} \cap \text{Validation Plant Groups} = \emptyset$ for all folds.
- **Preprocessing Isolation**: PLS-DA models and `StandardScaler` models were fitted strictly within training sets; validation rows never influenced feature transformations.
- **Absence of Validation Tuning**: Hyperparameters (`max_iter=300`, $C=1.0$, `random_state=42`) were fixed prior to cross-validation with zero tuning on validation scores.

---

## 13. Plant-7 Inconclusive Observations Handling

- **Observations**: `1623917492929.jpg`, `1623917512920.jpg`, `1623917534250.jpg` (indices 5610, 5611, 5612).
- **Plant Group**: `screenhouse_v3_p7` (`is_trainable = False`).
- **Audit Verification**:
  - In Folds 1, 2, 3, and 5: Present in the training partition, but excluded before model fitting ($N_{\text{train\_fit}}$ = 6,141, 6,218, 6,131, 6,113).
  - In Fold 4: Present in the validation partition ($N_{\text{val}} = 1,560$).
  - Model Optimization: Exactly **0 inconclusive observations** were ever used in any model fitting dataset.

---

## 14. Determinism Audit

Repeated evaluation of the saved models on validation features yielded identical predictions and probability vectors to machine precision ($0.000000$ difference across all 7,685 samples).

---

## 15. Consolidate Artifact Inventory

Saved in [`data/processed/final_results/`](file:///d:/Cassava%20Research/cassava-early-disease-detection/data/processed/final_results/) and mirrored in [`processed/final_results/`](file:///d:/Cassava%20Research/cassava-early-disease-detection/processed/final_results/):

```text
data/processed/final_results/
├── oof_predictions.csv              # Full 7,685-row observation-level results table
├── oof_probabilities.npy            # Full 7,685 × 3 probability matrix (float32)
├── oof_summary.json                 # Comprehensive summary metrics and distributions
├── fold_metrics.csv                 # Detailed fold-by-fold validation metrics
├── aggregate_confusion_matrix.csv   # 3 × 3 aggregate out-of-fold confusion matrix
├── per_class_metrics.csv            # Detailed per-class precision, recall, specificity, F1
├── early_stage_metrics.json         # Early-stage subset evaluation breakdown (6,281 samples)
├── generalization_gap.csv           # Train vs validation performance and gaps
├── baseline_comparison.csv          # Spectral vs Image vs Multimodal comparisons
└── results_integrity_report.json    # Complete forensic audit and integrity checks
```

---

## 16. Final Verification Verdict

| Verification Criterion | Evaluated Result | Status |
| :--- | :--- | :---: |
| **A. Verification Verdict** | All invariants, metrics, and models verified. | **PASS** |
| **B. Exact OOF Coverage** | Exactly 7,685 / 7,685 rows covered; 0 duplicate; 0 missing. | **PASS** |
| **C. Prediction Reproducibility** | 0 mismatches across all 5 folds. | **PASS** |
| **D. Probability Integrity** | Sum to 1.0, bounded [0, 1], finite, argmax matches label. | **PASS** |
| **E. Leakage Status** | 0 row overlap, 0 plant-group overlap, frozen scalers. | **PASS** |
| **F. Metric Agreement** | Recomputed values strictly match approved Step 7 results. | **PASS** |
| **G. Plant-7 Handling** | Excluded from all model fitting; retained in Fold 4 val. | **PASS** |
| **H. Generalization Assessment** | Generalization gap observed; no evidence of problematic overfitting. | **PASS** |
| **I. Test Suite Status** | Dedicated test suite (`test_final_results.py`): 15/15 passed. | **PASS** |
| **J. Full Suite Status** | Full repository test suite: 92/92 passed. | **PASS** |

---

### Conservative Scientific Conclusion
Under strictly controlled, 5-fold plant-grouped cross-validation on 7,685 paired cassava observations, the locked Tier-1 multimodal baseline (76-D early fusion + multinomial Logistic Regression) achieved an overall Macro F1 of **0.8131 ± 0.0210** (pop SD) / **0.8131 ± 0.0234** (sample SD) and an early-stage Macro F1 of **0.7909 ± 0.0190** (pop SD) / **0.7909 ± 0.0213** (sample SD). 

The multimodal baseline performs very similarly to the spectral-only baseline ($0.8141 \pm 0.0214$ Macro F1), while the handcrafted visual branch performs substantially lower ($0.4419 \pm 0.0136$ Macro F1). A measurable generalization gap is observed ($+0.0668$ on average), with no evidence of problematic overfitting or data leakage. All results have been fully consolidated and independently verified.
