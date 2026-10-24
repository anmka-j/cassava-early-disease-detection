# Step 2 Audit Report: Labels, Dimensions, Plant IDs & Metadata Resolution

**Pipeline Stage**: Step 2 (Locked Tier-1 Cassava Early Disease Detection Pipeline)  
**Status**: **PASSED WITH DOCUMENTED EXCEPTIONS**  
**Working Dataset Cohort**: Exactly **7,685 paired observations** (100% matched Blue spectrum + Green spectrum + leaf image on disk).

---

## 1. Dataset Verification
* **Blue Observations**: 7,685 rows $\times$ 3,648 spectral channels (indices 5–3652).
* **Green Observations**: 7,685 matched rows $\times$ 3,648 spectral channels (indices 5–3652).
* **Unpaired Observations**: 30 G-only observations in Screenhouse Week 11 are excluded from paired multimodal modeling.
* **Leaf Imagery**: 7,685 / 7,685 observations (100.00%) have physically verified images on disk.
* **Spectral Dimensionality**: Guaranteed exactly `(7685, 3648)` for B and `(7685, 3648)` for G.

---

## 2. Class Label Verification
* **Label Provenance**: Labels are derived strictly from dataset metadata (`class`), never from image directory names.
* **Adjudicated Target Class Distribution**:
  * **Class 1 (HLT - Healthy)**: **3,612 observations** (47.00%)
  * **Class 2 (CBSD - Cassava Brown Streak Disease)**: **1,939 observations** (25.23%)
  * **Class 3 (CMD - Cassava Mosaic Disease)**: **2,134 observations** (27.77%)
  * **Total**: **7,685 observations**
* **Class Distribution by Experiment**:
  * **Field (N = 3,636)**: HLT = 1,671 | CBSD = 915 | CMD = 1,050
  * **Screenhouse (N = 4,049)**: HLT = 1,941 | CBSD = 1,024 | CMD = 1,084

---

## 3. Metadata Mismatch Resolution Table

| Mismatch Category | Affected Rows | Status | Action Taken & Scientific Justification |
| :--- | :---: | :---: | :--- |
| **Variety B vs G** | **60** | **Resolved** | In Field Week 10, B CSV recorded `variety = 3` for all 60 rows. In all other 14 weeks, Block A plants are Variety 1 and Block B plants are Variety 2. Normalized to canonical values from G CSV (30 rows to Variety 1, 30 rows to Variety 2). |
| **Plant `'1O'` vs `'10'`** | **3** | **Resolved** | In Screenhouse Week 15 (Variety 2), B CSV recorded plant `'1O'` (letter O) instead of `'10'`. Normalized to canonical string `'10'`. Preserves continuous plant tracking across all 19 weeks. |
| **Leaf 2 vs 3** | **2** | **Unresolved Exception (Retained)** | In Screenhouse W13 V3 P9 and W15 V1 P9, only 2 HLT leaf samples were taken. B recorded leaves 1 & 2; G recorded leaves 1 & 3. Both observations are preserved without fabricating a correction. Leaf ID is not used in features or plant grouping (0% model impact). |
| **Class/Treatment B vs G** | **30** | **Adjudicated with Audit Tracking** | In Screenhouse Week 11 (Variety 3, Plants 1–10), B recorded HLT (1) while G recorded CMD (3). Audited against visual and RT-PCR titer: 27 asymptomatic samples (`expert_score=1.0`, negative titer) resolved to Class 1 (`is_trainable=True`); 3 contradictory Plant 7 samples marked `inconclusive` (`is_trainable=False`, retained for audit). |

---

## 4. Plant Grouping & Macro Plant Groups (Static CV)
* **Plant Group Formula**: `plant_group = source_experiment + '_v' + variety + '_p' + plant`
* **True Physical Macro Groups**: Exactly **59 physical plant groups**:
  * **Field**: **30 plant groups** (10 plants $\times$ 3 varieties)
  * **Screenhouse**: **29 plant groups** (9 plants in Var 1, 10 plants in Var 2, 10 plants in Var 3)
* *Note on Group Count*: In raw B data, the typo `'1O'` created a spurious 60th group (`screenhouse_v2_p1O`). Normalizing `'1O'` $\rightarrow$ `'10'` correctly merges Week 15 into `screenhouse_v2_p10`, establishing the true physical count of 59 plant groups.
* **Leakage-Safe CV Invariant**: Zero plant overlap across folds under `StratifiedGroupKFold(n_splits=5)`.

---

## 5. Early-Stage Evaluation Subset Audit
* **Operational Definition**:
  $$\text{Early-Stage Mask} = (\text{class} == 1) \lor (\text{class} \in \{2, 3\} \land \text{expert\_score} == 1.0)$$
* **Early-Stage Cohort Size**: **6,281 observations** (81.73% of the 7,685 cohort).
  * Class 1 (HLT): 3,612 observations
  * Class 2 (CBSD asymptomatic): 1,102 observations
  * Class 3 (CMD asymptomatic): 1,567 observations
* **Non-Early Cohort Size**: **1,404 observations** (`expert_score` $\ge 2.0$, or NaN in disease classes).
* **Missing Value Handling**: Missing `expert_score` (NaN) in disease classes safely evaluates to `False`, excluding them from the early-stage proxy subset without dropping rows.

---

## 6. Feature Restriction Confirmation
* Confirmed that `class`, `expert_score`, `chemical_test`, `treatment_group`, image folder names, and conflict flags are **STRICTLY EXCLUDED** from model input features.
* The 76-D input representation consists exclusively of:
  * 20 PLS-DA spectral components (derived strictly from raw 7,296 SNV B+G channels).
  * 56 handcrafted visual descriptors (derived strictly from letterboxed 384$\times$384 RGB images).

---

## 7. Next Step Readiness
* **Step 2 Status**: **PASSED WITH DOCUMENTED EXCEPTIONS**
* **Cohort Intact**: Full 7,685-observation cohort preserved.
* **Step 3 Status**: **NOT STARTED** (awaiting user review).
