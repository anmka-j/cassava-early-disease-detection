# Final Pre-Step-3 Reconciliation Audit Report

**Pipeline Stage**: Final Reconciliation Prior to Step 3  
**Status**: **READY FOR STEP 3**  
**Dataset Census**: Exactly **7,685 paired observations** (7,682 trainable, 3 inconclusive).

---

## 1. Leaf Mismatches (Part A)
### Can the 2 leaf conflicts be resolved?
**No, they cannot and should not be forcibly resolved.** They must be retained as documented metadata exceptions.

### Detailed Investigation:
1. **Observation 1 (`1625125881447.jpg`)**:
   - Screenhouse, Week 13, Variety 3, Plant 9, Treatment 1 (HLT).
   - Acquired at `07:51:21 UTC`, exactly 36.7 seconds after Obs #1 (`1625125844715.jpg` at `07:50:44 UTC`).
   - Plant 9 was sampled for exactly 3 leaves in all other 15 weeks. In Week 13, only **two** leaf scans were ever recorded for this plant.
   - Blue CSV recorded them sequentially as leaves `[1, 2]`. Green CSV recorded them as leaves `[1, 3]`.
   - No third image or scan exists anywhere on disk or in the raw CSVs.
2. **Observation 2 (`1626333094991.jpg`)**:
   - Screenhouse, Week 15, Variety 1, Plant 9, Treatment 1 (HLT).
   - Acquired at `07:11:34 UTC`, exactly 48.9 seconds after Obs #1 (`1626333046128.jpg` at `07:10:46 UTC`).
   - Plant 9 was sampled for exactly 3 leaves in all other 15 weeks. In Week 15, only **two** leaf scans were ever recorded.
   - Blue CSV recorded them sequentially as leaves `[1, 2]`. Green CSV recorded them as leaves `[1, 3]`.
3. **Scientific Decision**:
   - There is no ground-truth physical record to verify whether the technician sampled anatomical leaf position 2 or anatomical leaf position 3.
   - Fabricating a replacement value would be unscientific and arbitrary.
   - Both observations represent 100% valid physical measurements with verified Blue spectra, Green spectra, and images on disk.
   - **Model Impact**: **Zero (0.00%)**. The `leaf` index column is never used in feature extraction, target disease labeling, or cross-validation grouping.

---

## 2. Physical Plant Count (Part B & C)
### Is the correct number 59 or 60?
**The correct physical macro plant count is exactly 59.**

### Investigation & Census:
1. **Origin of the Number 60**:
   - The planned agricultural experiment was designed around 60 potential plot units (3 varieties $\times$ 10 plants in Field, 3 varieties $\times$ 10 plants in Screenhouse).
   - However, in Screenhouse Variety 1, **only 9 plants were ever established or sampled** (Plants 1–9; Plant 10 does not exist in any week or either CSV). This reduced the physical units to 59.
   - In raw Blue CSV, a typographical error in Week 15 labeled Screenhouse Variety 2 Plant 10 as `'1O'` (letter O). This created an artificial 60th string identifier (`screenhouse_v2_p1O`).
2. **Verification of the `'1O' \rightarrow '10'` Correction**:
   - Screenhouse Variety 2 Plant 10 is tracked across Weeks 1–14 and Weeks 16–19 in Blue CSV.
   - In Week 15, Plant 10 disappears in Blue CSV, while `'1O'` appears for exactly that one week.
   - In Green CSV, Plant 10 is recorded correctly as `'10'` in Week 15, and `'1O'` does not exist.
   - Normalizing `'1O' \rightarrow '10'` unifies Week 15 into Plant 10's continuous 19-week longitudinal record.
3. **Complete Physical Macro Plant Census**:

| Experiment | Variety | Physical Plant IDs | Count |
| :--- | :---: | :--- | :---: |
| **Field** | V1 | `['1', '2', '3', '4', '5', '6', '7', '8', '9', '10']` | 10 |
| **Field** | V2 | `['1', '2', '3', '4', '5', '6', '7', '8', '9', '10']` | 10 |
| **Field** | V3 | `['1', '2', '3', '4', '5', '6', '7', '8', '9', '10']` | 10 |
| **Screenhouse** | V1 | `['1', '2', '3', '4', '5', '6', '7', '8', '9']` | 9 |
| **Screenhouse** | V2 | `['1', '2', '3', '4', '5', '6', '7', '8', '9', '10']` | 10 |
| **Screenhouse** | V3 | `['1', '2', '3', '4', '5', '6', '7', '8', '9', '10']` | 10 |
| **Total Field** | | | **30** |
| **Total Screenhouse** | | | **29** |
| **Total Macro Plant Groups** | | | **59** |

*(Note: At the individual inoculation level, tracking `treatment_group` yields 176 biological plants: 90 in Field and 86 in Screenhouse).*

---

## 3. Static CV Grouping (Part D)
* **Final Static CV Grouping Rule**:
  $$\text{plant\_group} = \text{source\_experiment} + \text{"\_v"} + \text{variety} + \text{"\_p"} + \text{plant}$$
  *(with Field Week 10 variety normalized and typographical `'1O' \rightarrow '10'` resolved).*
* **Number of Unique Groups**: Exactly **59** macro groups.
* **Why This Grouping Is Correct**:
  - It conservatively binds all treatment cohorts (control, CBSD-inoculated, CMD-inoculated) sharing the same genotype and physical plot location into the same cross-validation fold.
  - Guarantees 0% biometric plant leakage and 0% spatial microclimate leakage between training and validation folds.

---

## 4. Leakage Test (Part E)
Simulated across all 5 folds using `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`:

| Fold | Train Rows | Validation Rows | Train Groups | Validation Groups | Group Overlap | Biological Overlap | Trainable in Val | Inconclusive in Val | Val Class 1 | Val Class 2 | Val Class 3 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | 6,144 | 1,541 | 47 | 12 | **0** | **0** | 1,541 | 0 | 47.0% | 26.5% | 26.5% |
| **2** | 6,221 | 1,464 | 48 | 11 | **0** | **0** | 1,464 | 0 | 46.9% | 25.1% | 27.9% |
| **3** | 6,134 | 1,551 | 47 | 12 | **0** | **0** | 1,551 | 0 | 47.3% | 25.3% | 27.3% |
| **4** | 6,125 | 1,560 | 47 | 12 | **0** | **0** | 1,557 | 3 | 46.9% | 24.4% | 28.7% |
| **5** | 6,116 | 1,569 | 47 | 12 | **0** | **0** | 1,569 | 0 | 46.8% | 24.7% | 28.4% |

* **Zero Leakage**: All 5 folds have strictly **0 group overlap** and strictly **0 biological plant overlap**.
* **Stratification**: Class proportions remain stable across all validation folds ($\sim 47.0\%$ HLT, $\sim 25.2\%$ CBSD, $\sim 27.8\%$ CMD).

---

## 5. Plant-7 Conflict Observations (Part F)
* **Status**: The 3 contradictory samples (`1623917492929.jpg`, `1623917512920.jpg`, `1623917534250.jpg`) from Screenhouse Week 11 Plant 7:
  - Remain in the master dataset (7,685 rows intact).
  - Explicitly flagged with `conflict_status = 'inconclusive'` and `is_trainable = False`.
  - Automatically partitioned into Fold 4 alongside the rest of `screenhouse_v3_p7`.
  - In Folds 1, 2, 3, and 5 (where Plant 7 is in the training split), they are safely excluded from model training loss.

---

## 6. Final Cohort Summary (Part G)
* **Original Blue Rows**: 7,685
* **Original Green Rows**: 7,715
* **Paired Master Cohort**: **7,685** (0 dropped rows)
* **Images on Disk**: **7,685 / 7,685** (100.00% verified)
* **Trainable Observations**: **7,682**
* **Inconclusive Observations**: **3**
* **Final Class Counts**:
  - Class 1 (HLT): 3,612 (47.00%)
  - Class 2 (CBSD): 1,939 (25.23%)
  - Class 3 (CMD): 2,134 (27.77%)

---

## 7. Final Decision
### **`READY FOR STEP 3`**

All underlying scientific questions, metadata discrepancies, physical plant counts, and cross-validation invariants are fully reconciled and verified against the raw data.
