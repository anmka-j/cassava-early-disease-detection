# Step 7 Final Audit Corrections & Traceability Record

**Pipeline Stage**: Step 7 Independent Audit & Scientific Quality Review  
**Date of Audit**: October 8, 2026  
**Status**: **COMPLETED & VERIFIED**  
**Associated Audit Report**: [`reports/step7_multimodal_logistic_regression_audit.md`](file:///d:/Cassava%20Research/cassava-early-disease-detection/reports/step7_multimodal_logistic_regression_audit.md)  

---

## 1. What Was Originally Reported

The initial draft of the Step 7 audit report documented:
- Implementation of the 76-dimensional multimodal representation ($20 \text{ PLS spectral} + 56 \text{ standardized image features}$).
- Out-of-fold validation metrics across the 5 frozen plant-grouped folds:
  - Accuracy: $0.8307 \pm 0.0187$
  - Overall Macro F1: $0.8131 \pm 0.0210$
  - Early-Stage Macro F1: $0.7909 \pm 0.0190$
- Inadvertent phrasing inaccuracies:
  - Stated that the 3 inconclusive Plant-7 observations "were never in any training partition".
  - Called precision "high specificity (89.9% precision)".
  - Described the spectral and image baseline comparisons without distinguishing between the current frozen-fold evaluations and the historical pre-Step-4 benchmark.
  - Included speculative biological/regularization claims (e.g., claiming the experiment "confirms that early-stage viral infections are visually asymptomatic" and "56 of the 76 features carry low early-stage signal").
  - Did not report training set metrics or calculate the training-vs-validation generalization gap.

---

## 2. What Was Found During the Independent Audit

The independent forensic audit investigated seven core aspects:

1. **Implementation & Invariant Verification**:
   - Confirmed that the frozen Step 4 folds, Step 5 PLS features, and Step 6 image features were reused without refitting or re-scaling.
   - Verified that the 3 inconclusive Plant-7 observations (`screenhouse_v3_p7`, `is_trainable = False`) were strictly excluded prior to model optimization.
   - Verified that no metadata columns (`expert_score`, `chemical_test`, `treatment_group`, folder names) entered feature arrays.
2. **Plant-7 Partition Status**:
   - The 3 inconclusive Plant-7 observations were present in the training partition for Folds 1, 2, 3 and 5, but were excluded before Logistic Regression fitting. They were therefore never used in model optimization. In Fold 4 they remained in validation for audit coverage. The initial draft wording ("never in any training partition") was factually inaccurate and has been corrected.
3. **Metric Definitions & Terminology**:
   - Precision ($\frac{TP}{TP+FP} = 89.94\%$) was mistakenly called specificity. True specificity ($\frac{TN}{TN+FP}$) for Class 1 (HLT) is actually **90.98%**.
4. **Baseline Comparability**:
   - The baseline comparison table reported values generated under the current frozen Step 4 folds alongside descriptions matching historical benchmarks ($0.8117 \pm 0.0073$, $0.4387 \pm 0.0103$), risking confusion between the historical benchmark and the current frozen-fold run.
5. **Overfitting vs Generalization Gap Reassessment**:
   - The initial audit draft did not report training set metrics. An intermediate revision calculated the training metrics (87.99% Macro F1 vs 81.31% Val Macro F1, gap = +0.0668) but initially interpreted this gap as "mild evidence of overfitting". Upon rigorous methodological reassessment, the evidence supports an observed generalization gap under grouped cross-validation, but does not justify labeling the model as overfit.
6. **Scientific Rigor & Attribution**:
   - Overstated causal claims about biological asymptomaticness, unproven feature importance weighting, contradictory "unregularized/L2" descriptions, and speculative causal reasons for Fold 1 were recalibrated to strictly reflect empirical model evidence.

---

## 3. Detailed Summary of Corrections Made

| Item | Original Text / State | Corrected Text / State | Rationale |
| :--- | :--- | :--- | :--- |
| **Plant-7 Handling** | "The 3 inconclusive observations were never in any training partition." | "The 3 inconclusive Plant-7 observations were present in the training partition for Folds 1, 2, 3 and 5, but were excluded before Logistic Regression fitting. They were therefore never used in model optimization. In Fold 4 they remained in validation for audit coverage." | Accurate reflection of group-based fold assignment and programmatic filtering before optimization. |
| **Precision vs Specificity** | "Healthy leaves are identified with high sensitivity (90.3% recall) and high specificity (89.9% precision)." | "Healthy leaves achieved approximately 90.3% recall, 91.0% specificity, and 90.1% F1 across folds." | Precision $\frac{TP}{TP+FP}$ is mathematically distinct from Specificity $\frac{TN}{TN+FP}$. Both are now explicitly defined and reported. |
| **Baseline Distinction** | Single baseline table without context on historical benchmark. | Explicitly distinguished **Current Frozen-Fold Evaluation** (Step 7) from **Historical Reference Benchmark (Pre-Step-4)**. | Clarifies that historical values used a pre-reconciliation split, while current baselines are strict apples-to-apples runs on the final 59-group folds. |
| **Scientific Claim on Visual Signal** | "Because 56 of the 76 features carry low early-stage signal..." | "The multimodal model performs very similarly to the spectral-only model, indicating that the handcrafted image branch provides limited additional predictive benefit under this fixed linear fusion setup." | Avoids unmeasured assertions; strictly reports empirical model behavior. |
| **Scientific Claim on Asymptomaticness** | "This confirms the fundamental biological premise... that early-stage viral infections are visually asymptomatic." | "The relatively weak image-only performance indicates that the selected handcrafted visual descriptors provide limited predictive information for the early-stage classification task in this dataset." | Machine learning descriptors cannot prove biological asymptomaticness; statement restricted to model evidence. |
| **Model Regularization Phrasing** | Referred to "unregularized/standard L2-penalized linear models". | "The observed training–validation difference represents a measurable generalization gap in the fixed L2-regularized Logistic Regression model." | Eliminates contradictory description; model uses standard L2 regularization. |
| **Fold 1 Discrepancy Attribution** | Attributed Fold 1 gap to "out-of-distribution generalization difficulty on the specific plant cohort". | "Fold 1 shows the largest training–validation gap and the lowest validation Macro F1. The present analysis does not establish a specific causal reason for this fold-level difference." | Eliminates unsupported causal claims. |
| **Overfitting Conclusion Reassessment** | Originally unmeasured, then labeled "mild evidence of overfitting". | "A training–validation generalization gap is observed (mean Macro F1 gap = 0.0668), but the available cross-validation evidence does not establish problematic overfitting. Training Macro F1 is stable across folds, validation performance is also stable across folds, and no validation-driven tuning or leakage was identified. The observed gap should therefore be interpreted as a generalization gap rather than definitive evidence of overfitting." | Methodologically sound distinction between expected generalization gap and problematic overfitting. |
| **SD Explicit Labels** | Reported SD without specifying sample vs population. | Both sample SD ($N-1$) and population SD ($N$) are explicitly labeled. | Transparent mathematical precision. |

---

## 4. Did the Corrections Change the Actual ML Experiment or Results?

**NO.**
- The model architectures, feature matrices, predictions, probabilities, and validation metrics remain **100% identical and intact**:
  - Out-of-fold Accuracy: $0.8307 \pm 0.0187$ (pop) / $0.8307 \pm 0.0209$ (sample)
  - Overall Macro F1: $0.8131 \pm 0.0210$ (pop) / $0.8131 \pm 0.0234$ (sample)
  - Early-Stage Macro F1: $0.7909 \pm 0.0190$ (pop) / $0.7909 \pm 0.0213$ (sample)
- Zero models were refitted or tuned.
- The original audit interpreted the training–validation gap as mild evidence of overfitting. After reassessment, the available evidence supports reporting a measurable generalization gap but does not establish problematic overfitting. No ML experiment, model, fold assignment, prediction, or metric was changed.
- The corrections represent an editorial, terminological, and methodological audit that strengthens scientific defensibility without compromising empirical integrity.

---

## 5. Training vs Validation Generalization Assessment

### Summary Table

| Fold | Train Accuracy | Train Macro F1 | Val Accuracy | Val Macro F1 | Macro-F1 Gap ($\text{Train} - \text{Val}$) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **Fold 1** | 0.8992 | 0.8879 | 0.7956 | 0.7734 | **+0.1145** (+11.45%) |
| **Fold 2** | 0.8918 | 0.8806 | 0.8313 | 0.8151 | **+0.0655** (+6.55%) |
| **Fold 3** | 0.8893 | 0.8782 | 0.8337 | 0.8159 | **+0.0623** (+6.23%) |
| **Fold 4** | 0.8914 | 0.8791 | 0.8455 | 0.8303 | **+0.0488** (+4.88%) |
| **Fold 5** | 0.8852 | 0.8738 | 0.8477 | 0.8308 | **+0.0429** (+4.29%) |
| **Mean ± SD (Sample)** | **0.8914 ± 0.0051** | **0.8799 ± 0.0051** | **0.8307 ± 0.0209** | **0.8131 ± 0.0234** | **+0.0668 ± 0.0283** |
| **Mean ± SD (Population)** | **0.8914 ± 0.0046** | **0.8799 ± 0.0046** | **0.8307 ± 0.0187** | **0.8131 ± 0.0210** | **+0.0668 ± 0.0253** |

### Generalization Assessment & Overfitting Reassessment
**Verdict**: **Generalization gap observed; no evidence of problematic overfitting**.

- **Scientific Evaluation**:
  > **Generalization Assessment:** A measurable training–validation Macro F1 gap was observed (0.0668 on average), indicating that performance on held-out plant groups is lower than performance on the corresponding training data. However, this gap alone does not establish problematic overfitting. Training and validation performance are reasonably stable across folds, and no leakage or validation-driven tuning was identified. Therefore, the present experiment provides evidence of a generalization gap but does not justify labeling the model as definitively overfit.
- **Fold 1 Observation**: Fold 1 shows the largest training–validation gap (+0.1145) and the lowest validation Macro F1 (0.7734). The present analysis does not establish a specific causal reason for this fold-level difference.
- **Model Regularization Context**: The observed training–validation difference represents a measurable generalization gap in the fixed $L_2$-regularized Logistic Regression model.
- **Folds 2–5 Distribution**: Folds 2, 3, 4, and 5 exhibit modest gaps ranging from +0.0429 to +0.0655.

---

## 6. Final Audit Verdicts & Recommendation

| Audit Criterion | Finding | Status |
| :--- | :--- | :---: |
| **A. Implementation Status** | Strict 76-D early fusion; frozen Step 4 folds; no data loss. | **PASS** |
| **B. Leakage Status** | 0% row overlap; 0% plant-group overlap; frozen scalers. | **PASS** |
| **C. Overfitting Status** | Generalization gap observed (mean gap 0.0668); no evidence of problematic overfitting. | **PASS** |
| **D. Metric Correctness** | All confusion matrices, precisions, recalls, specificities verified. | **PASS** |
| **E. Scientific Wording** | Terminology corrected; unsupported claims removed; Plant-7 partition description exact. | **PASS** |
| **F. Baseline Comparability** | Current frozen-fold baselines clearly separated from historical benchmark. | **PASS** |
| **G. Project Progression** | Can the project proceed to the next pipeline step? | **YES** |

### Recommendation
With the completion of this final audit and the rectification of all documentation inaccuracies, the locked Tier-1 multimodal baseline (76-D early fusion + multinomial Logistic Regression) is scientifically sound, fully reproducible, and defensible. The project is cleared to proceed to the subsequent modeling phase upon human review.
