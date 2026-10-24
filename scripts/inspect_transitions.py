"""
scripts/inspect_transitions.py

Deep inspection of disease transitions over time.
Analyzes:
1. When do plants transition from HLT (1) to CBSD (2) or CMD (3)?
2. At the plant level: how does class label evolve week-by-week?
3. In field vs screenhouse: what weeks do transitions happen?
4. Are there reverse transitions (e.g. CBSD -> HLT or CMD -> HLT)?
5. Detailed counts for Part 1 questions.
"""

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.preprocessing.preprocess import load_and_align_datasets, resolve_label_conflicts

def inspect_transitions():
    raw_dir = "D:/Cassava Research/Cassava_Cleaned"
    conflicts_path = os.path.join(raw_dir, "class_label_conflicts_for_review.csv")
    df_aligned, _, _, _ = load_and_align_datasets(raw_dir)
    df = resolve_label_conflicts(df_aligned, conflicts_path)
    
    print("=" * 80)
    print("EXACT TRANSITION ANALYSIS")
    print("=" * 80)
    
    # 1. Look at plant_group (60 units as defined in preprocess.py: source_experiment + '_v' + variety + '_p' + plant)
    # Let's see how each plant's label behaves across weeks
    # For each plant and each week, what is the majority or set of labels?
    
    # Let's also check: Why did field_v1_p1 have class 1, 2, 3 in week 4?
    # Let's inspect treatment_group in field and screenhouse:
    print("Treatment group distribution by source_experiment:")
    print(pd.crosstab(df['source_experiment'], df['treatment_group']))
    
    print("\nHow is class related to treatment_group?")
    print(pd.crosstab(df['treatment_group'], df['class'], margins=True))
    
    # Check if a plant in field has multiple treatment_groups:
    print("\nDo individual plant_groups have multiple treatment_groups?")
    tg_per_plant = df.groupby('plant_group')['treatment_group'].nunique()
    print(f"Number of plant_groups with multiple treatment_groups: {(tg_per_plant > 1).sum()} / {df['plant_group'].nunique()}")
    
    # Now let's analyze by biological plant entity:
    # Entity A: plant_group (60 physical groups in current CV)
    # Entity B: full biological plant = source_experiment + '_v' + variety + '_p' + plant + '_t' + treatment_group (177 plants)
    
    for entity_name, group_col in [("Current CV Group (60 Plant Groups)", "plant_group"), 
                                   ("Individual Inoculation Plant (177 Plants)", "full_plant_id")]:
        if group_col == "full_plant_id":
            df['full_plant_id'] = (
                df['source_experiment'].astype(str) + '_v' +
                df['variety'].astype(str) + '_p' +
                df['plant'].astype(str) + '_t' +
                df['treatment_group'].astype(str)
            )
            
        print("\n" + "#" * 60)
        print(f"ANALYSIS FOR: {entity_name} ({df[group_col].nunique()} units)")
        print("#" * 60)
        
        # Track weekly modal / unanimous class per unit
        unit_transitions = []
        hlt_to_cbsd = 0
        hlt_to_cmd = 0
        other_trans = 0
        pure_hlt = 0
        pure_cbsd = 0
        pure_cmd = 0
        mixed_within_week = 0
        
        for u, grp in df.groupby(group_col):
            weeks = sorted(grp['week'].unique())
            # Check weekly classes
            weekly_classes = []
            has_mixed_week = False
            for w in weeks:
                w_classes = grp[grp['week'] == w]['class'].unique()
                if len(w_classes) > 1:
                    has_mixed_week = True
                weekly_classes.append((w, list(w_classes)))
            if has_mixed_week:
                mixed_within_week += 1
                
            # Check unique classes across the entire lifetime of this unit
            all_classes = set(grp['class'].unique())
            if all_classes == {1}:
                pure_hlt += 1
            elif all_classes == {2}:
                pure_cbsd += 1
            elif all_classes == {3}:
                pure_cmd += 1
            elif all_classes == {1, 2}:
                hlt_to_cbsd += 1
            elif all_classes == {1, 3}:
                hlt_to_cmd += 1
            else:
                other_trans += 1
                
            unit_transitions.append({
                'unit': u,
                'exp': grp['source_experiment'].iloc[0],
                'classes': sorted(list(all_classes)),
                'weeks': weeks,
                'num_weeks': len(weeks),
                'weekly_classes': weekly_classes
            })
            
        print(f"Total units: {len(unit_transitions)}")
        print(f"Units with ONLY HLT (Class 1) throughout: {pure_hlt}")
        print(f"Units with ONLY CBSD (Class 2) throughout: {pure_cbsd}")
        print(f"Units with ONLY CMD (Class 3) throughout: {pure_cmd}")
        print(f"Units with HLT and CBSD ({ {1, 2} }): {hlt_to_cbsd}")
        print(f"Units with HLT and CMD ({ {1, 3} }): {hlt_to_cmd}")
        print(f"Units with all 3 or other transitions: {other_trans}")
        print(f"Units having multiple different classes in the EXACT SAME week: {mixed_within_week}")

    # Let's inspect the exact week transitions for the 177 plants:
    print("\n" + "=" * 80)
    print("DETAILED TIMELINE OF TRANSITIONS FOR INDIVIDUAL INOCULATION PLANTS (177)")
    print("=" * 80)
    
    # In 177 plants, let's see when the label changes from 1 to 2 or 1 to 3:
    cbsd_trans_weeks = []
    cmd_trans_weeks = []
    reversals = []
    
    for u, grp in df.groupby('full_plant_id'):
        weeks = sorted(grp['week'].unique())
        prev_cls = None
        for w in weeks:
            curr_classes = grp[grp['week'] == w]['class'].values
            # Most common class this week
            vals, counts = np.unique(curr_classes, return_counts=True)
            curr_mode = vals[np.argmax(counts)]
            
            if prev_cls is not None and curr_mode != prev_cls:
                if prev_cls == 1 and curr_mode == 2:
                    cbsd_trans_weeks.append((u, grp['source_experiment'].iloc[0], w))
                elif prev_cls == 1 and curr_mode == 3:
                    cmd_trans_weeks.append((u, grp['source_experiment'].iloc[0], w))
                elif prev_cls in [2, 3] and curr_mode == 1:
                    reversals.append((u, grp['source_experiment'].iloc[0], prev_cls, curr_mode, w))
            prev_cls = curr_mode
            
    print(f"HLT -> CBSD transition events count: {len(cbsd_trans_weeks)}")
    if cbsd_trans_weeks:
        print("  Sample HLT -> CBSD transitions (unit, exp, week of transition):")
        print(cbsd_trans_weeks[:10])
        print("  Weeks where HLT -> CBSD transition occurs:", pd.Series([w for _, _, w in cbsd_trans_weeks]).value_counts().to_dict())
        
    print(f"\nHLT -> CMD transition events count: {len(cmd_trans_weeks)}")
    if cmd_trans_weeks:
        print("  Sample HLT -> CMD transitions (unit, exp, week of transition):")
        print(cmd_trans_weeks[:10])
        print("  Weeks where HLT -> CMD transition occurs:", pd.Series([w for _, _, w in cmd_trans_weeks]).value_counts().to_dict())
        
    print(f"\nReversal transitions (Disease -> HLT) count: {len(reversals)}")
    if reversals:
        print("  Sample reversal events:", reversals[:10])

    # Check whether the same plant contains early HLT observations followed by disease-labelled observations:
    print("\nDoes the same plant contain early HLT observations followed by disease-labelled observations?")
    early_hlt_then_disease = 0
    for u, grp in df.groupby('full_plant_id'):
        weeks = sorted(grp['week'].unique())
        early_weeks = [w for w in weeks if w <= 3]
        later_weeks = [w for w in weeks if w > 3]
        
        early_classes = set(grp[grp['week'].isin(early_weeks)]['class'].unique())
        later_classes = set(grp[grp['week'].isin(later_weeks)]['class'].unique())
        
        if early_classes == {1} and any(c in [2, 3] for c in later_classes):
            early_hlt_then_disease += 1
            
    print(f"Number of individual plants with early weeks (1-3) exclusively HLT and later weeks containing disease: {early_hlt_then_disease} / {df['full_plant_id'].nunique()}")
    
    # Check field vs screenhouse temporal structures:
    print("\n" + "=" * 80)
    print("FIELD VS SCREENHOUSE TEMPORAL STRUCTURES")
    print("=" * 80)
    for exp in ['field', 'screenhouse']:
        sub = df[df['source_experiment'] == exp]
        print(f"\n--- {exp.upper()} ---")
        print(f"Total rows: {len(sub)}")
        print(f"Plant groups (current CV): {sub['plant_group'].nunique()}")
        print(f"Full plant IDs (with treatment): {sub['full_plant_id'].nunique()}")
        print(f"Unique weeks: {sorted(sub['week'].unique())} (Count = {sub['week'].nunique()})")
        print(f"Week range: Week {sub['week'].min()} to Week {sub['week'].max()}")
        print(f"Class distribution: {sub['class'].value_counts().to_dict()}")
        
        # Check transition week in this experiment
        exp_cbsd = [x for x in cbsd_trans_weeks if x[1] == exp]
        exp_cmd = [x for x in cmd_trans_weeks if x[1] == exp]
        print(f"HLT -> CBSD transitions: {len(exp_cbsd)}")
        print(f"HLT -> CMD transitions: {len(exp_cmd)}")

if __name__ == "__main__":
    inspect_transitions()
