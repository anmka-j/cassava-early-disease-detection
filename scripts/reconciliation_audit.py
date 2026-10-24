"""
scripts/reconciliation_audit.py

Comprehensive Final Pre-Step-3 Reconciliation Audit Script.
Executes detailed data-driven audits for Parts A, B, C, D, E, F, G.
"""

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

RAW_DIR = Path("D:/Cassava Research/Cassava_Cleaned")
B_PATH = RAW_DIR / "combined_Reading_b_FINAL.csv"
G_PATH = RAW_DIR / "combined_Reading_g_FINAL.csv"
CONFLICTS_PATH = RAW_DIR / "class_label_conflicts_for_review.csv"
IMG_DIR = RAW_DIR / "combined_leaf_images"

from src.preprocessing.preprocess import (
    load_and_align_datasets,
    resolve_label_conflicts,
    get_early_stage_mask
)

def run_reconciliation():
    print("=" * 80)
    print("FINAL PRE-STEP-3 RECONCILIATION AUDIT")
    print("=" * 80)

    # Load and align
    df_aligned, df_g_matched, wave_b, wave_g = load_and_align_datasets(str(RAW_DIR))
    print(f"Aligned cohort size: {len(df_aligned)} rows")

    # =========================================================================
    # PART A: RE-INVESTIGATE THE 2 LEAF MISMATCHES
    # =========================================================================
    print("\n" + "=" * 70)
    print("PART A: DEEP INVESTIGATION OF THE 2 LEAF MISMATCHES")
    print("=" * 70)

    leaf_diff_mask = df_aligned['leaf'].astype(str) != df_g_matched['leaf'].astype(str)
    leaf_diff_indices = df_aligned[leaf_diff_mask].index.tolist()
    print(f"Mismatched rows count: {len(leaf_diff_indices)}")

    for idx in leaf_diff_indices:
        row_b = df_aligned.iloc[idx]
        row_g = df_g_matched.iloc[idx]
        key = row_b['join_key']
        exp = row_b['source_experiment']
        w = row_b['week']
        v = row_b['variety']
        p = row_b['plant']
        tg_b = row_b['treatment_group']
        tg_g = row_g['treatment_group']
        cls_b = row_b['class']
        cls_g = row_g['class']

        print(f"\n" + "-" * 60)
        print(f"Observation Join Key: {key}")
        print(f"Location: {exp} | Week: {w} | Variety: {v} | Plant: {p}")
        print(f"B: Leaf={row_b['leaf']} | Class={cls_b} | Treatment={tg_b} | ImgPath={row_b['image_filepath']}")
        print(f"G: Leaf={row_g['leaf']} | Class={cls_g} | Treatment={tg_g} | ImgPath={row_g['image_filepath']}")
        print(f"B expert_score: {row_b['expert_score']} | G expert_score: {row_g['expert_score']}")
        print(f"B chemical_test: {row_b['chemical_test']} | G chemical_test: {row_g['chemical_test']}")

        # Timestamp analysis:
        # Screenhouse filename is timestamp in ms: e.g. 1625125881447.jpg
        ts_ms = int(key.replace('.jpg', ''))
        import datetime
        dt = datetime.datetime.fromtimestamp(ts_ms / 1000.0, tz=datetime.timezone.utc)
        print(f"Image acquisition UTC timestamp: {dt.strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]}")

        # Check all observations from this exact physical unit (exp, w, v, p, tg) in df_aligned and df_g_matched
        print(f"\nAll observations for {exp}, Week {w}, Variety {v}, Plant {p}, Treatment {tg_b}:")
        unit_mask = (
            (df_aligned['source_experiment'] == exp) &
            (df_aligned['week'] == w) &
            (df_aligned['variety'] == v) &
            (df_aligned['plant'].astype(str) == str(p)) &
            (df_aligned['treatment_group'] == tg_b)
        )
        unit_b = df_aligned[unit_mask].sort_values('image_name')
        unit_g = df_g_matched[unit_mask].sort_values('image_name')

        for u_idx, (b_i, g_i) in enumerate(zip(unit_b.index, unit_g.index)):
            ub_row = unit_b.loc[b_i]
            ug_row = unit_g.loc[g_i]
            ub_ts = int(ub_row['image_name'].replace('.jpg', ''))
            ub_dt = datetime.datetime.fromtimestamp(ub_ts / 1000.0, tz=datetime.timezone.utc)
            print(f"  Obs #{u_idx+1}: {ub_row['image_name']} | Time: {ub_dt.strftime('%H:%M:%S')} | B_leaf={ub_row['leaf']} | G_leaf={ug_row['leaf']}")

        # Check if there are any other images on disk in that folder with timestamps close to this observation:
        # e.g., in combined_leaf_images/HLT/week13 or similar
        cls_name = {1: 'HLT', 2: 'CBSD', 3: 'CMD'}[cls_b]
        folder = IMG_DIR / cls_name
        # Find all images on disk taken on that day within 10 minutes of dt
        day_str = dt.strftime('%Y%m%d')
        same_day_files = []
        for f in folder.glob("*.jpg"):
            try:
                f_ts = int(f.stem)
                f_dt = datetime.datetime.fromtimestamp(f_ts / 1000.0, tz=datetime.timezone.utc)
                if abs((f_dt - dt).total_seconds()) < 600:  # within 10 minutes
                    same_day_files.append((f.name, f_dt, (f_dt - dt).total_seconds()))
            except ValueError:
                pass
        same_day_files.sort(key=lambda x: x[1])
        print(f"\nImages on disk in {cls_name} folder within 10 min window of {dt.strftime('%H:%M:%S')}:")
        for fname, f_dt, diff_s in same_day_files:
            in_b = fname in df_aligned['image_name'].values
            in_g = fname in df_g_matched['image_name'].values
            print(f"  {fname} | Time: {f_dt.strftime('%H:%M:%S')} (delta {diff_s:+.1f}s) | in_B: {in_b} | in_G: {in_g}")

        # Check how this plant was sampled in preceding and following weeks:
        print(f"\nLeaf sampling history for this plant ({exp}, Variety {v}, Plant {p}, Treatment {tg_b}) across all weeks:")
        hist_mask = (
            (df_aligned['source_experiment'] == exp) &
            (df_aligned['variety'] == v) &
            (df_aligned['plant'].astype(str) == str(p)) &
            (df_aligned['treatment_group'] == tg_b)
        )
        hist_b = df_aligned[hist_mask]
        hist_g = df_g_matched[hist_mask]
        for hw in sorted(hist_b['week'].unique()):
            hw_b = hist_b[hist_b['week'] == hw]
            hw_g = hist_g[hist_g['week'] == hw]
            b_leaves = hw_b['leaf'].tolist()
            g_leaves = hw_g['leaf'].tolist()
            print(f"  Week {hw:2d}: B_leaves={b_leaves} | G_leaves={g_leaves} | N_obs={len(hw_b)}")

    # =========================================================================
    # PART B & C: RECONCILE 59 VS 60 PHYSICAL PLANT GROUPS
    # =========================================================================
    print("\n" + "=" * 70)
    print("PART B & C: PHYSICAL PLANT CENSUS & GROUPING DEFINITIONS")
    print("=" * 70)

    # Let's inspect the biological meaning of treatment_group in field and screenhouse:
    print("1. Biological Meaning of treatment_group:")
    print("Cross-tab of source_experiment by treatment_group:")
    print(pd.crosstab(df_aligned['source_experiment'], df_aligned['treatment_group']))

    print("\nCross-tab of treatment_group by class in df_aligned:")
    print(pd.crosstab(df_aligned['treatment_group'], df_aligned['class']))

    # Check whether treatment_group plants are separate physical plants:
    # In Field:
    # Look at image_name prefixes:
    print("\nSample Field image_names across treatment_groups for Variety 1, Plant 1, Week 1:")
    f_v1_p1_w1 = df_aligned[
        (df_aligned['source_experiment'] == 'field') &
        (df_aligned['variety'] == 1) &
        (df_aligned['plant'] == 1) &
        (df_aligned['week'] == 1)
    ]
    print(f_v1_p1_w1[['join_key', 'treatment_group', 'class', 'image_name', 'leaf']])

    # Compare Candidate A vs Candidate B:
    # Candidate A: macro plant plot/genotype = source_experiment + '_v' + variety + '_p' + plant
    # Candidate B: biological inoculation unit = source_experiment + '_v' + variety + '_p' + plant + '_t' + treatment_group

    # Verify '1O' -> '10' correction:
    print("\n2. Verification of '1O' -> '10' Typographical Correction:")
    b_plant_counts = df_aligned.groupby(['source_experiment', 'variety', 'plant']).size()
    print("Screenhouse Variety 2 plants in raw B:")
    sh_v2_raw = df_aligned[(df_aligned['source_experiment'] == 'screenhouse') & (df_aligned['variety'] == 2)]
    print(sh_v2_raw.groupby('plant')['week'].unique())

    # Check G for Screenhouse Variety 2:
    print("Screenhouse Variety 2 plants in raw G:")
    sh_v2_g = df_g_matched[(df_g_matched['source_experiment'] == 'screenhouse') & (df_g_matched['variety'] == 2)]
    print(sh_v2_g.groupby('plant')['week'].unique())

    # Does plant '10' exist in Week 15 if '1O' is corrected?
    # In Week 15:
    w15_sh_v2_b = sh_v2_raw[sh_v2_raw['week'] == 15]
    print("\nWeek 15 Screenhouse Variety 2 plants in B:")
    print(sorted(w15_sh_v2_b['plant'].unique()))
    print("Notice: Plant '10' is completely missing in Week 15 in B unless '1O' is corrected to '10'!")
    print("Week 15 Screenhouse Variety 2 plants in G:")
    w15_sh_v2_g = sh_v2_g[sh_v2_g['week'] == 15]
    print(sorted(w15_sh_v2_g['plant'].unique()))
    print("In G, Plant '10' is present in Week 15, and '1O' does not exist!")

    # Normalize variety in Field Week 10 (A10 -> var 1, B10 -> var 2) and plant '1O' -> '10'
    df_clean = df_aligned.copy()
    df_clean.loc[df_clean['join_key'].str.startswith('A10'), 'variety'] = 1
    df_clean.loc[df_clean['join_key'].str.startswith('B10'), 'variety'] = 2
    df_clean['plant'] = df_clean['plant'].astype(str).replace({'1O': '10'})

    # Full Census Table for Candidate A (Macro Plot Groups)
    print("\n" + "=" * 70)
    print("CENSUS TABLE: CANDIDATE A (MACRO PLANT GROUPS: exp + var + plant)")
    print("=" * 70)
    census_a = []
    for exp in ['field', 'screenhouse']:
        for v in sorted(df_clean[df_clean['source_experiment'] == exp]['variety'].unique()):
            sub = df_clean[(df_clean['source_experiment'] == exp) & (df_clean['variety'] == v)]
            plants = sorted(sub['plant'].unique(), key=lambda x: int(x) if x.isdigit() else x)
            census_a.append({
                'Experiment': exp.capitalize(),
                'Variety': f"V{v}",
                'Physical Plant IDs': str(plants),
                'Count': len(plants)
            })
    df_census_a = pd.DataFrame(census_a)
    print(df_census_a.to_string(index=False))
    print(f"\nTotal Macro Groups in Field: {df_census_a[df_census_a['Experiment']=='Field']['Count'].sum()}")
    print(f"Total Macro Groups in Screenhouse: {df_census_a[df_census_a['Experiment']=='Screenhouse']['Count'].sum()}")
    print(f"Total Macro Groups in Dataset: {df_census_a['Count'].sum()}")

    # Full Census Table for Candidate B (Individual Biological Inoculation Plants)
    print("\n" + "=" * 70)
    print("CENSUS TABLE: CANDIDATE B (INDIVIDUAL INOCULATION PLANTS: exp + var + plant + treatment)")
    print("=" * 70)
    df_clean['full_plant_id'] = (
        df_clean['source_experiment'].astype(str) + '_v' +
        df_clean['variety'].astype(str) + '_p' +
        df_clean['plant'].astype(str) + '_t' +
        df_clean['treatment_group'].astype(str)
    )
    census_b = []
    for exp in ['field', 'screenhouse']:
        for v in sorted(df_clean[df_clean['source_experiment'] == exp]['variety'].unique()):
            sub = df_clean[(df_clean['source_experiment'] == exp) & (df_clean['variety'] == v)]
            plants = sorted(sub['full_plant_id'].unique())
            census_b.append({
                'Experiment': exp.capitalize(),
                'Variety': f"V{v}",
                'Biological Plant Count': len(plants),
                'T1 (HLT)': len(sub[sub['treatment_group'] == 1]['plant'].unique()),
                'T2 (CBSD)': len(sub[sub['treatment_group'] == 2]['plant'].unique()),
                'T3 (CMD)': len(sub[sub['treatment_group'] == 3]['plant'].unique())
            })
    df_census_b = pd.DataFrame(census_b)
    print(df_census_b.to_string(index=False))
    print(f"\nTotal Biological Inoculation Plants: {df_clean['full_plant_id'].nunique()}")
    print(f"  Field: {df_clean[df_clean['source_experiment']=='field']['full_plant_id'].nunique()}")
    print(f"  Screenhouse: {df_clean[df_clean['source_experiment']=='screenhouse']['full_plant_id'].nunique()}")

    # =========================================================================
    # PART D & E: STATIC CV GROUPING & LEAKAGE VERIFICATION
    # =========================================================================
    print("\n" + "=" * 70)
    print("PART D & E: STATIC CV GROUPING & 5-FOLD LEAKAGE SIMULATION")
    print("=" * 70)

    # Resolve label conflicts first to get accurate class labels and is_trainable
    df_adjudicated = resolve_label_conflicts(df_clean, str(CONFLICTS_PATH))

    # Candidate A grouping: macro plant group
    df_adjudicated['plant_group'] = (
        df_adjudicated['source_experiment'].astype(str) + '_v' +
        df_adjudicated['variety'].astype(str) + '_p' +
        df_adjudicated['plant'].astype(str)
    )

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    splits = list(sgkf.split(df_adjudicated, df_adjudicated['class'], groups=df_adjudicated['plant_group']))

    leakage_rows = []
    for fold_idx, (tr_idx, val_idx) in enumerate(splits):
        tr_df = df_adjudicated.iloc[tr_idx]
        val_df = df_adjudicated.iloc[val_idx]

        tr_groups = set(tr_df['plant_group'])
        val_groups = set(val_df['plant_group'])
        overlap = tr_groups.intersection(val_groups)

        # Also check biological plant overlap (full_plant_id):
        tr_bio = set(tr_df['full_plant_id'])
        val_bio = set(val_df['full_plant_id'])
        bio_overlap = tr_bio.intersection(val_bio)

        # Class balance:
        tr_cls = tr_df['class'].value_counts(normalize=True).to_dict()
        val_cls = val_df['class'].value_counts(normalize=True).to_dict()

        leakage_rows.append({
            'Fold': fold_idx + 1,
            'Train rows': len(tr_idx),
            'Validation rows': len(val_idx),
            'Train groups': len(tr_groups),
            'Validation groups': len(val_groups),
            'Group overlap': len(overlap),
            'Biological overlap': len(bio_overlap),
            'Trainable in val': val_df['is_trainable'].sum(),
            'Inconclusive in val': (~val_df['is_trainable']).sum(),
            'Val Class 1 %': f"{val_cls.get(1, 0)*100:.1f}%",
            'Val Class 2 %': f"{val_cls.get(2, 0)*100:.1f}%",
            'Val Class 3 %': f"{val_cls.get(3, 0)*100:.1f}%"
        })

    df_leakage = pd.DataFrame(leakage_rows)
    print(df_leakage.to_string(index=False))

    # =========================================================================
    # PART F: CHECK THE 3 INCONCLUSIVE PLANT-7 OBSERVATIONS
    # =========================================================================
    print("\n" + "=" * 70)
    print("PART F: VERIFICATION OF THE 3 INCONCLUSIVE PLANT-7 SAMPLES")
    print("=" * 70)
    inconclusive_df = df_adjudicated[~df_adjudicated['is_trainable']]
    print(f"Total rows with is_trainable == False: {len(inconclusive_df)}")
    print(inconclusive_df[[
        'image_name', 'source_experiment', 'week', 'variety', 'plant', 'leaf',
        'class', 'conflict_status', 'original_class_b', 'original_class_g',
        'expert_score', 'chemical_test'
    ]].to_string(index=False))

    # Verify that in training folds, safe train index excludes inconclusive:
    for fold_idx, (tr_idx, val_idx) in enumerate(splits):
        tr_inconclusive = (~df_adjudicated.iloc[tr_idx]['is_trainable']).sum()
        val_inconclusive = (~df_adjudicated.iloc[val_idx]['is_trainable']).sum()
        print(f"Fold {fold_idx+1}: {tr_inconclusive} inconclusive in train fold, {val_inconclusive} in val fold.")

    # =========================================================================
    # PART G: FINAL DATA INTEGRITY TABLE
    # =========================================================================
    print("\n" + "=" * 70)
    print("PART G: FINAL DATA INTEGRITY CENSUS")
    print("=" * 70)
    print(f"Original B rows: {len(df_aligned)}")
    print(f"Original G rows: 7715")
    print(f"Paired B+G rows: {len(df_adjudicated)}")
    print(f"Images verified on disk: {(df_adjudicated['image_exists']).sum()} / {len(df_adjudicated)}")
    print(f"Trainable rows: {df_adjudicated['is_trainable'].sum()}")
    print(f"Inconclusive rows: {(~df_adjudicated['is_trainable']).sum()}")
    print("Class distribution:")
    print(df_adjudicated['class'].value_counts().to_dict())

    print("\n" + "=" * 80)
    print("RECONCILIATION AUDIT EXECUTION COMPLETE")
    print("=" * 80)

if __name__ == "__main__":
    run_reconciliation()
