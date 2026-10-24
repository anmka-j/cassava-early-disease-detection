"""
scripts/temporal_feasibility_analysis.py

Comprehensive Data-Driven Feasibility Analysis of Temporal & Sequential Modelling
for Cassava Early Disease Detection.

Analyzes:
1. Plant groups, observation counts, and distributions.
2. Temporal continuity and week spans per plant across field and screenhouse.
3. Disease state transitions across weeks (HLT -> CBSD, HLT -> CMD, static labels).
4. Leaf-level vs. plant-level temporal tracking.
5. Feasibility of sequence construction (sequence-to-state, forecasting, data leakage).
6. Quantitative counts of available sequences under different sliding window lengths.
"""

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd

# Add repo root to path
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.preprocessing.preprocess import (
    load_and_align_datasets,
    resolve_label_conflicts,
    get_early_stage_mask,
)

def run_analysis():
    raw_dir = "D:/Cassava Research/Cassava_Cleaned"
    conflicts_path = os.path.join(raw_dir, "class_label_conflicts_for_review.csv")
    
    print("=" * 80)
    print("LOADING DATASET FOR TEMPORAL FEASIBILITY AUDIT")
    print("=" * 80)
    df_aligned, df_g_matched, wave_cols_b, wave_cols_g = load_and_align_datasets(raw_dir)
    df = resolve_label_conflicts(df_aligned, conflicts_path)
    
    print(f"\nTotal aligned rows: {len(df)}")
    print(f"Total trainable rows: {df['is_trainable'].sum()}")
    print(f"Columns present: {df.columns.tolist()[:15]}...")
    
    # -------------------------------------------------------------
    # PART 1: Physical Plant Groups & Longitudinal Distribution
    # -------------------------------------------------------------
    print("\n" + "=" * 80)
    print("PART 1: TEMPORAL STRUCTURE & LONGITUDINAL CENSUS")
    print("=" * 80)
    
    # Check plant_group definition
    # plant_group = source_experiment + '_v' + variety + '_p' + plant
    unique_plants = df['plant_group'].unique()
    num_plants = len(unique_plants)
    print(f"Total Unique Physical Plant Groups: {num_plants}")
    
    # Breakdown by environment
    env_breakdown = df.groupby('source_experiment')['plant_group'].nunique()
    print("\nPlant groups by environment:")
    print(env_breakdown)
    
    # Observations per plant
    obs_per_plant = df.groupby('plant_group').size()
    print(f"\nObservations per plant:")
    print(f"  Min: {obs_per_plant.min()}")
    print(f"  Max: {obs_per_plant.max()}")
    print(f"  Median: {obs_per_plant.median():.1f}")
    print(f"  Mean: {obs_per_plant.mean():.1f}")
    print(f"  Standard Deviation: {obs_per_plant.std():.1f}")
    
    # Distribution of observations per plant by experiment
    print("\nObservations per plant by source_experiment:")
    for exp in df['source_experiment'].unique():
        sub = df[df['source_experiment'] == exp]
        sub_obs = sub.groupby('plant_group').size()
        print(f"  [{exp}] Plants: {sub['plant_group'].nunique()}, Obs per plant: Min={sub_obs.min()}, Max={sub_obs.max()}, Med={sub_obs.median():.1f}, Mean={sub_obs.mean():.1f}")

    # Weeks per plant
    weeks_per_plant = df.groupby('plant_group')['week'].nunique()
    print(f"\nUnique weeks per plant:")
    print(f"  Min: {weeks_per_plant.min()}")
    print(f"  Max: {weeks_per_plant.max()}")
    print(f"  Median: {weeks_per_plant.median():.1f}")
    print(f"  Mean: {weeks_per_plant.mean():.1f}")
    
    # Examine week values
    print(f"\nAll unique weeks in dataset: {sorted(df['week'].unique())}")
    
    # Check week continuity / missing weeks per plant
    print("\nTemporal continuity audit per plant:")
    plant_week_spans = []
    missing_weeks_count = 0
    for p, grp in df.groupby('plant_group'):
        weeks = sorted(grp['week'].unique())
        min_w, max_w = min(weeks), max(weeks)
        expected_weeks = set(range(min_w, max_w + 1))
        actual_weeks = set(weeks)
        missing = expected_weeks - actual_weeks
        has_missing = len(missing) > 0
        if has_missing:
            missing_weeks_count += 1
        plant_week_spans.append({
            'plant_group': p,
            'source_experiment': grp['source_experiment'].iloc[0],
            'variety': grp['variety'].iloc[0],
            'min_week': min_w,
            'max_week': max_w,
            'num_weeks': len(weeks),
            'span': max_w - min_w + 1,
            'missing_weeks': sorted(list(missing)),
            'has_missing': has_missing,
            'num_observations': len(grp)
        })
    df_spans = pd.DataFrame(plant_week_spans)
    print(f"  Total plants with missing weeks within their active span: {missing_weeks_count} / {num_plants}")
    if missing_weeks_count > 0:
        print("  Sample plants with missing weeks:")
        print(df_spans[df_spans['has_missing']][['plant_group', 'source_experiment', 'min_week', 'max_week', 'num_weeks', 'missing_weeks']].head(10))

    # Compare field vs screenhouse week schedules
    print("\nWeeks present by source_experiment:")
    for exp in df['source_experiment'].unique():
        exp_weeks = sorted(df[df['source_experiment'] == exp]['week'].unique())
        print(f"  {exp}: {exp_weeks} (Count: {len(exp_weeks)})")
        
    # Observations per plant per week
    obs_per_plant_week = df.groupby(['source_experiment', 'plant_group', 'week']).size()
    print(f"\nObservations per (plant, week):")
    print(f"  Min: {obs_per_plant_week.min()}")
    print(f"  Max: {obs_per_plant_week.max()}")
    print(f"  Median: {obs_per_plant_week.median():.1f}")
    print(f"  Mean: {obs_per_plant_week.mean():.1f}")
    print("  Frequency of observation counts per (plant, week):")
    print(obs_per_plant_week.value_counts().sort_index().to_dict())

    # -------------------------------------------------------------
    # PART 2: Disease Transitions & Class Trajectories Over Time
    # -------------------------------------------------------------
    print("\n" + "=" * 80)
    print("PART 2: DISEASE TRAJECTORIES & STATE TRANSITIONS OVER TIME")
    print("=" * 80)
    
    # Check how 'class' is defined per plant over time
    # Does 'class' change over time for any plant?
    classes_per_plant = df.groupby('plant_group')['class'].nunique()
    multi_class_plants = classes_per_plant[classes_per_plant > 1]
    print(f"Number of plants with multiple distinct class labels over time: {len(multi_class_plants)} / {num_plants}")
    
    if len(multi_class_plants) > 0:
        print("\nPlants with multiple classes over time:")
        for p in multi_class_plants.index:
            sub = df[df['plant_group'] == p].sort_values('week')
            cls_by_week = sub.groupby('week')['class'].unique().to_dict()
            print(f"  Plant {p} ({sub['source_experiment'].iloc[0]}): {cls_by_week}")
    else:
        print("  NOTICE: 0 plants have multiple classes over time in the 'class' column!")
        
    # Check treatment_group vs class
    print("\nCross-tabulation of plant_group by treatment_group and class:")
    plant_meta = df.groupby('plant_group')[['source_experiment', 'treatment_group', 'class']].first()
    print(pd.crosstab(plant_meta['treatment_group'], plant_meta['class'], margins=True))
    
    # Check expert_score trajectory over time per plant
    print("\nExpert score trajectories over time:")
    # Check min and max expert_score per plant
    exp_score_stats = df.groupby('plant_group')['expert_score'].agg(['min', 'max', 'nunique'])
    varying_score_plants = exp_score_stats[exp_score_stats['nunique'] > 1]
    print(f"Number of plants where expert_score varies over time: {len(varying_score_plants)} / {num_plants}")
    
    # Check whether expert_score transitions from 1.0 (asymptomatic) to >1.0 (symptomatic)
    hlt_to_symptom_plants = []
    always_symptomatic_plants = []
    always_asymptomatic_plants = []
    
    for p, grp in df.groupby('plant_group'):
        p_class = grp['class'].iloc[0]
        grp_sorted = grp.sort_values('week')
        scores_by_week = grp_sorted.groupby('week')['expert_score'].median()
        min_score = scores_by_week.min()
        max_score = scores_by_week.max()
        first_score = scores_by_week.iloc[0]
        last_score = scores_by_week.iloc[-1]
        
        if p_class != 1:  # diseased plant (CBSD or CMD)
            if first_score == 1.0 and max_score > 1.0:
                hlt_to_symptom_plants.append((p, p_class, grp['source_experiment'].iloc[0], dict(scores_by_week)))
            elif min_score > 1.0:
                always_symptomatic_plants.append((p, p_class, grp['source_experiment'].iloc[0]))
            elif max_score == 1.0:
                always_asymptomatic_plants.append((p, p_class, grp['source_experiment'].iloc[0]))

    print(f"\nDiseased plants (CBSD / CMD) symptom onset dynamics (expert_score):")
    print(f"  Plants starting asymptomatic (score 1.0) and developing symptoms (>1.0): {len(hlt_to_symptom_plants)}")
    print(f"  Plants that are symptomatic throughout all recorded weeks: {len(always_symptomatic_plants)}")
    print(f"  Plants that remain asymptomatic (score 1.0) throughout all recorded weeks: {len(always_asymptomatic_plants)}")
    
    # Breakdown of HLT -> symptom transitions by disease:
    hlt_to_cbsd = [x for x in hlt_to_symptom_plants if x[1] == 2]
    hlt_to_cmd = [x for x in hlt_to_symptom_plants if x[1] == 3]
    print(f"    - Inoculated CBSD plants with symptom onset (1.0 -> >1.0): {len(hlt_to_cbsd)}")
    print(f"    - Inoculated CMD plants with symptom onset (1.0 -> >1.0): {len(hlt_to_cmd)}")
    
    print("\nDetailed list of plants showing symptom progression (score 1.0 -> >1.0):")
    for p, cls_id, exp, trajectory in hlt_to_symptom_plants:
        cls_name = {1: 'HLT', 2: 'CBSD', 3: 'CMD'}[cls_id]
        print(f"  Plant {p} | Exp: {exp} | Class: {cls_name} | Trajectory: {trajectory}")

    # Check chemical_test trajectory over time
    print("\nChemical test / RT-PCR viral titer trajectories over time:")
    chem_stats = df.groupby('plant_group')['chemical_test'].agg(['min', 'max', 'nunique'])
    print(f"Number of plants where chemical_test is recorded: {(df.groupby('plant_group')['chemical_test'].count() > 0).sum()} / {num_plants}")
    
    # -------------------------------------------------------------
    # PART 3: Leaf-level Tracking Across Weeks
    # -------------------------------------------------------------
    print("\n" + "=" * 80)
    print("PART 3: LEAF IDENTIFICATION & INDIVIDUAL LEAF TRACKING")
    print("=" * 80)
    
    # Check 'leaf' column
    print(f"Unique values in 'leaf' column: {df['leaf'].unique()}")
    print("Observation counts per leaf ID:")
    print(df['leaf'].value_counts())
    
    # Check if the SAME leaf ID is tracked across weeks
    print("\nCan individual leaves be tracked longitudinally across weeks?")
    leaf_plant_week = df.groupby(['plant_group', 'leaf'])['week'].nunique()
    print(f"Number of unique (plant_group, leaf) combinations: {len(leaf_plant_week)}")
    print(f"Number of weeks a given (plant_group, leaf) is observed:")
    print(f"  Min: {leaf_plant_week.min()}")
    print(f"  Max: {leaf_plant_week.max()}")
    print(f"  Median: {leaf_plant_week.median():.1f}")
    print(f"  Mean: {leaf_plant_week.mean():.1f}")
    print("Frequency of week counts per leaf:")
    print(leaf_plant_week.value_counts().sort_index().to_dict())
    
    # Are leaves destructively sampled or non-destructively tracked?
    # Check how many readings per leaf per week:
    leaf_obs_per_week = df.groupby(['plant_group', 'week', 'leaf']).size()
    print(f"Readings per (plant, week, leaf): min={leaf_obs_per_week.min()}, max={leaf_obs_per_week.max()}, med={leaf_obs_per_week.median()}")

    # -------------------------------------------------------------
    # PART 4: Sequence Construction Feasibility
    # -------------------------------------------------------------
    print("\n" + "=" * 80)
    print("PART 4: SEQUENCE CONSTRUCTION & DATASET SIZE")
    print("=" * 80)
    
    # If sequences are built at the PLANT level (e.g. weekly feature vectors):
    # Total plants = 60
    # What would be the number of training and validation samples in a 5-fold CV?
    print(f"Total plant units: {num_plants}")
    print(f"In a 5-fold plant-grouped CV:")
    print(f"  Training plants per fold: {int(num_plants * 0.8)} plants")
    print(f"  Validation plants per fold: {int(num_plants * 0.2)} plants")
    
    # Sliding window sequence counts:
    # Suppose window length W in [2, 3, 4, 5, 6] weeks
    # Predict next week (W+1) or predict current week (W)
    for W in [2, 3, 4, 5]:
        total_valid_windows_next_week = 0
        total_valid_windows_curr_week = 0
        valid_windows_by_disease = {1: 0, 2: 0, 3: 0}
        progression_windows = 0 # where state actually changes from asymptomatic to symptomatic
        
        for p, grp in df.groupby('plant_group'):
            p_class = grp['class'].iloc[0]
            weeks = sorted(grp['week'].unique())
            # Check continuous sequences of length W
            for i in range(len(weeks)):
                # Window: weeks[i : i+W]
                if i + W <= len(weeks):
                    window_weeks = weeks[i : i+W]
                    # Check if strictly consecutive weeks
                    if window_weeks[-1] - window_weeks[0] == W - 1:
                        total_valid_windows_curr_week += 1
                        valid_windows_by_disease[p_class] += 1
                        
                        # Can it predict next week?
                        if i + W < len(weeks) and weeks[i + W] == window_weeks[-1] + 1:
                            total_valid_windows_next_week += 1
                            
                            # Check if symptom score progressed between window end and next week
                            score_curr = grp[grp['week'] == window_weeks[-1]]['expert_score'].median()
                            score_next = grp[grp['week'] == weeks[i + W]]['expert_score'].median()
                            if score_curr == 1.0 and score_next > 1.0:
                                progression_windows += 1
                                
        print(f"\nWindow Length W = {W} weeks:")
        print(f"  Valid consecutive windows for Sequence-to-Current-State: {total_valid_windows_curr_week}")
        print(f"    - Distribution by class: HLT={valid_windows_by_disease[1]}, CBSD={valid_windows_by_disease[2]}, CMD={valid_windows_by_disease[3]}")
        print(f"  Valid consecutive windows for Next-Week Prediction (W -> W+1): {total_valid_windows_next_week}")
        print(f"  Windows showing actual Asymptomatic -> Symptomatic transition: {progression_windows}")
        print(f"  Training set size per fold (80%): ~{int(total_valid_windows_curr_week * 0.8)} sequences")
        print(f"  Validation set size per fold (20%): ~{int(total_valid_windows_curr_week * 0.2)} sequences")

    # What if sequences are formed at the LEAF level?
    print("\nIf sequences were attempted at the (plant, leaf) level:")
    for W in [2, 3, 4]:
        leaf_windows = 0
        for (p, l), grp in df.groupby(['plant_group', 'leaf']):
            weeks = sorted(grp['week'].unique())
            for i in range(len(weeks)):
                if i + W <= len(weeks):
                    w_sub = weeks[i : i+W]
                    if w_sub[-1] - w_sub[0] == W - 1:
                        leaf_windows += 1
        print(f"  Consecutive leaf sequences of length {W}: {leaf_windows}")

    # Summary of static vs dynamic labels
    print("\n" + "=" * 80)
    print("PART 5: DATASET GROUND TRUTH NATURE (STATIC VS DYNAMIC LABELS)")
    print("=" * 80)
    print("Class label distribution across all rows:")
    print(df['class'].value_counts())
    print("\nClass label distribution per unique plant group:")
    print(plant_meta['class'].value_counts())
    print("\nDoes ANY plant have a class change from 1 (HLT) to 2 (CBSD) or 3 (CMD) in the dataset?")
    # Check whether the dataset has dynamic diagnostic labels or static experiment-level labels
    class_changes = 0
    for p, grp in df.groupby('plant_group'):
        if grp['class'].nunique() > 1:
            class_changes += 1
    print(f"Plants with class changes: {class_changes}")
    
    print("\n" + "=" * 80)
    print("ANALYSIS COMPLETE")
    print("=" * 80)

if __name__ == "__main__":
    run_analysis()
