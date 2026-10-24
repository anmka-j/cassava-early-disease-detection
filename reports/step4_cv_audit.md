# Step 4 Audit Report: Leakage-Safe 5-Fold Plant-Grouped Cross-Validation

**Project**: Cassava Early Disease Detection  
**Pipeline Stage**: Step 4 (Cross-Validation Split Only)  
**Status**: **COMPLETED & VERIFIED (PASSED ALL INVARIANTS)**  
**Working Dataset Cohort**: Exactly **7,685 paired observations** (100% matched Blue spectrum + Green spectrum + leaf image on disk).

---

## 1. Objective

Establish a deterministic, leakage-safe 5-fold cross-validation scheme grouped strictly at the physical macro plant level (`plant_group`). This step generates, validates, and persists the cross-validation fold assignments so that all subsequent model training, dimensionality reduction (such as fold-wise PLS-DA), feature scaling, and evaluation operate on identical partitions with zero biometric or observational data leakage.

This step performs **cross-validation partitioning only**. No model training, PLS-DA fitting, feature scaling, prediction, or metric calculation was performed.

---

## 2. Exact Cross-Validation Strategy

* **Algorithm**: `StratifiedGroupKFold` from `scikit-learn`
* **Configuration**:
  ```python
  StratifiedGroupKFold(
      n_splits=5,
      shuffle=True,
      random_state=42
  )
  ```
* **Partition Parameters**:
  * `X`: Row-level cohort observations ($N = 7685$)
  * `y`: Adjudicated disease class label (`class` $\in \{1, 2, 3\}$)
  * `groups`: Physical macro plant group (`plant_group`, 59 unique macro groups)
* **Partition Level**: Group-level partition across physical plant units. Observations from any given macro plant group appear exclusively in the training split OR the validation split for that fold.

---

## 3. Dataset and Cohort Used

The split was executed directly on the validated Step 3 cohort metadata:

* **Total Observations**: Exactly **7,685 paired observations**
* **Spectral Matrix Alignment**:
  * Blue SNV Matrix: `(7685, 3648)`
  * Green SNV Matrix: `(7685, 3648)`
  * Concatenated B+G SNV Matrix: `(7685, 7296)`
* **Physical Leaf Images**: 7,685 verified on disk (100.00% mapped)
* **Trainable Observations**: **7,682** (`is_trainable = True`)
* **Inconclusive Observations**: **3** (`is_trainable = False`, Screenhouse Week 11 Plant 7)
* **Source Experiment Distribution**:
  * Field: 3,636 observations
  * Screenhouse: 4,049 observations

---

## 4. Grouping Definition

* **Locked Grouping Formula**:
  $$\text{plant\_group} = \text{source\_experiment} + \text{"\_v"} + \text{variety} + \text{"\_p"} + \text{plant}$$
* **Total Macro Groups**: Exactly **59 physical plant groups**:
  * **Field**: **30 plant groups** (10 physical plants $\times$ 3 varieties)
  * **Screenhouse**: **29 plant groups** (9 physical plants in Variety 1, 10 physical plants in Variety 2, 10 physical plants in Variety 3)
* **Preserved Normalizations**:
  * Field Week 10 variety normalization: `A10` prefix $\rightarrow$ Variety 1, `B10` prefix $\rightarrow$ Variety 2.
  * Screenhouse Week 15 typographical normalization: Plant `'1O'` $\rightarrow$ Plant `'10'`.
  * `treatment_group` is **strictly excluded** from the Tier-1 macro plant grouping key to guarantee zero biometric or microclimate leakage between adjacent inoculation plots of the same genotype.

---

## 5. Fold Statistics

The complete summary of observation counts, plant group allocations, and class breakdowns across all five folds is detailed below:

| Fold (0-idx) | Fold (1-idx) | Train Rows | Val Rows | Total Rows | Train Groups | Val Groups | Total Groups | Group Overlap | Row Overlap | Inconclusive (Train) | Inconclusive (Val) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0** | **1** | 6,144 | 1,541 | 7,685 | 47 | 12 | 59 | **0** | **0** | 3 | 0 |
| **1** | **2** | 6,221 | 1,464 | 7,685 | 48 | 11 | 59 | **0** | **0** | 3 | 0 |
| **2** | **3** | 6,134 | 1,551 | 7,685 | 47 | 12 | 59 | **0** | **0** | 3 | 0 |
| **3** | **4** | 6,125 | 1,560 | 7,685 | 47 | 12 | 59 | **0** | **0** | 0 | 3 |
| **4** | **5** | 6,116 | 1,569 | 7,685 | 47 | 12 | 59 | **0** | **0** | 3 | 0 |

---

## 6. Leakage Checks

Every fold was evaluated against strict leakage invariants:

1. **Macro Group Overlap**: For every fold, $\text{train\_groups} \cap \text{val\_groups} = \emptyset$. **Zero overlapping plant groups** across all 5 folds.
2. **Row / Index Overlap**: For every fold, $\text{train\_rows} \cap \text{val\_rows} = \emptyset$. **Zero overlapping row indices** across all 5 folds.
3. **Partition Completeness**: In every fold, $\text{train\_groups} \cup \text{val\_groups}$ contains all 59 groups, and $\text{train\_rows} \cup \text{val\_rows}$ contains all 7,685 rows.
4. **Parameter Isolation**: Because folds are precomputed and frozen, transformations that learn parameters (e.g., PLS-DA in Step 5, scalers, models) will be fit strictly on the training partition of each fold.

---

## 7. Coverage Checks

* **Total Observations Covered**: Exactly **7,685** observations.
* **Validation Occurrence**: Every observation index appears in the validation partition **exactly once** across the 5 folds:
  $$\sum_{k=0}^{4} \mathbf{1}_{\{i \in \text{val}_k\}} = 1 \quad \forall i \in \{0, \dots, 7684\}$$
* **Unassigned Observations**: **0 unassigned rows**.
* **Cohort Integrity**: No observations were dropped, duplicated, or modified.

---

## 8. Class-Balance Checks

The distribution of target classes across the validation split of each fold is summarized below:

| Fold (1-idx) | Validation Rows | Val Class 1 (HLT) | Val Class 2 (CBSD) | Val Class 3 (CMD) | Val HLT % | Val CBSD % | Val CMD % |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | 1,541 | 724 | 409 | 408 | 46.98% | 26.54% | 26.48% |
| **2** | 1,464 | 687 | 368 | 409 | 46.93% | 25.14% | 27.94% |
| **3** | 1,551 | 734 | 393 | 424 | 47.32% | 25.34% | 27.34% |
| **4** | 1,560 | 732 | 381 | 447 | 46.92% | 24.42% | 28.65% |
| **5** | 1,569 | 735 | 388 | 446 | 46.85% | 24.73% | 28.43% |
| **Overall Dataset** | **7,685** | **3,612** | **1,939** | **2,134** | **47.00%** | **25.23%** | **27.77%** |

### Methodological Note on Balance
Because physical plant grouping is strictly enforced, validation fold sizes vary slightly (from 1,464 to 1,569 rows) and class percentages vary within a narrow band ($\sim 46.85\% - 47.32\%$ for HLT, $\sim 24.42\% - 26.54\%$ for CBSD, $\sim 26.48\% - 28.65\%$ for CMD). Stratification does not make grouped folds perfectly uniform, but it provides balanced class representation while strictly preserving the grouped invariant. This step only establishes the cross-validation structure and does not claim to prove generalization.

---

## 9. Inconclusive Plant-7 Handling

The three contradictory Screenhouse Week 11 Plant 7 observations (`1623917492929.jpg`, `1623917512920.jpg`, `1623917534250.jpg`):
* Belong to macro group `screenhouse_v3_p7`.
* Are assigned to **Fold 3 (Fold 4 in 1-indexed notation)** as part of `screenhouse_v3_p7`'s validation partition.
* In Folds 0, 1, 2, and 4 (where `screenhouse_v3_p7` is assigned to the training split partition), these rows carry `is_trainable = False` and **must be excluded from model training and loss fitting** in downstream steps.
* In Fold 3, they reside in the validation partition for audit retention and evaluation tracking.
* The 3 rows were not dropped or altered during Step 4.

---

## 10. Saved Artifacts

Reusable, deterministic cross-validation assignments were saved in both human-readable and machine-readable formats:

1. **CSV Artifact**: [`data/processed/fold_assignments.csv`](file:///d:/Cassava%20Research/cassava-early-disease-detection/data/processed/fold_assignments.csv) (and mirror [`processed/fold_assignments.csv`](file:///d:/Cassava%20Research/cassava-early-disease-detection/processed/fold_assignments.csv))
   * Exactly 7,685 rows preserving original observation indexing.
   * Key columns: `row_index`, `fold` (0-indexed: 0–4), `fold_1indexed` (1–5), `join_key`, `image_name`, `source_experiment`, `variety`, `plant`, `plant_group`, `class`, `is_trainable`, `conflict_status`.
2. **JSON Artifact**: [`data/processed/fold_assignments.json`](file:///d:/Cassava%20Research/cassava-early-disease-detection/data/processed/fold_assignments.json) (and mirror [`processed/fold_assignments.json`](file:///d:/Cassava%20Research/cassava-early-disease-detection/processed/fold_assignments.json))
   * Contains full indices for `train_indices`, `val_indices`, and `train_trainable_indices` for each fold.
   * Stores complete summary statistics and group lists for pipeline introspection.

---

## 11. Tests Executed and Results

* **Dedicated Step 4 Test Suite**: [`tests/test_step4_cv.py`](file:///d:/Cassava%20Research/cassava-early-disease-detection/tests/test_step4_cv.py)
  * `test_01_exactly_five_folds`: **PASSED** (verifies 5 folds, indices 0..4).
  * `test_02_deterministic_reproducibility`: **PASSED** (verifies bit-for-bit identical splits with `random_state=42`).
  * `test_03_zero_group_overlap_all_folds`: **PASSED** (verifies 0 group overlap across all 5 folds).
  * `test_04_zero_row_overlap_all_folds`: **PASSED** (verifies 0 row overlap across all 5 folds).
  * `test_05_every_row_appears_in_validation_exactly_once`: **PASSED** (verifies validation sum == 1 for all 7,685 rows).
  * `test_06_all_59_macro_groups_represented`: **PASSED** (verifies all 59 groups accounted for in every fold).
  * `test_07_observation_coverage_7685`: **PASSED** (verifies row sum == 7,685 in every fold).
  * `test_08_trainable_and_inconclusive_counts`: **PASSED** (verifies 7,682 trainable + 3 inconclusive).
  * `test_09_plant7_rows_grouped_and_excluded_from_train`: **PASSED** (verifies Plant 7 grouping into Fold 3 and flag preservation).
  * `test_10_saved_artifact_loads_identically`: **PASSED** (verifies `load_fold_assignments` loads identically from CSV).
  * `test_11_json_artifact_integrity`: **PASSED** (verifies JSON structure, total counts, and index consistency).
  * Result: **11 passed in 2.05s**.

* **Full Existing Test Suite**:
  * Total tests: **30 passed in 34.00s** ([`tests/test_pipeline.py`](file:///d:/Cassava%20Research/cassava-early-disease-detection/tests/test_pipeline.py) [8] + [`tests/test_step3_snv.py`](file:///d:/Cassava%20Research/cassava-early-disease-detection/tests/test_step3_snv.py) [11] + [`tests/test_step4_cv.py`](file:///d:/Cassava%20Research/cassava-early-disease-detection/tests/test_step4_cv.py) [11]).

---

## 12. Warnings and Discrepancies

* **No Discrepancies Found**: The 5 folds strictly adhere to all locked dataset and grouping specifications.
* **Inconclusive Handling Reminder**: In Step 5 (PLS-DA fitting), the 3 inconclusive Plant-7 observations must be masked out using `train_trainable_indices` (or `is_trainable == True`) so that PLS-DA latent variable estimation is not influenced by contradictory labels.

---

## 13. Hard Execution Boundary

> **“Step 4 establishes the leakage-safe grouped cross-validation structure only. PLS-DA, image feature extraction, scaling, feature fusion, Logistic Regression, prediction, and evaluation were NOT performed.”**
