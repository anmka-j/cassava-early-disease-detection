"""
scripts/inspect_alignment_step1.py

Comprehensive Step 1 Data Alignment & Integrity Verification
for the Cassava Early Disease Detection Pipeline.

Verifies:
A. Blue spectral CSV structure, columns, duplicates, missing keys.
B. Green spectral CSV structure, columns, duplicates, missing keys.
C. B <-> G matching, key construction, metadata consistency, dimension check.
D. Leaf image matching and disk existence.
E. Critical correctness audit sample table.
F. Mismatch root-cause investigation (the 30 extra rows in G).
"""

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

RAW_DIR = Path("D:/Cassava Research/Cassava_Cleaned")
B_PATH = RAW_DIR / "combined_Reading_b_FINAL.csv"
G_PATH = RAW_DIR / "combined_Reading_g_FINAL.csv"
IMG_DIR = RAW_DIR / "combined_leaf_images"

META_COLS = [
    'class', 'week', 'variety', 'plant', 'leaf', 'image_label', 'image_name',
    'expert_score', 'chemical_test', 'source_experiment', 'image_filepath',
    'treatment_group'
]

def run_step1_audit():
    print("=" * 80)
    print("STEP 1: THREE-SOURCE DATA ALIGNMENT AUDIT")
    print("=" * 80)
    
    # -------------------------------------------------------------------------
    # 1. Load raw data
    # -------------------------------------------------------------------------
    print("\n[1] Loading raw CSVs...")
    df_b_raw = pd.read_csv(B_PATH, low_memory=False)
    df_g_raw = pd.read_csv(G_PATH, low_memory=False)
    print(f"Loaded Blue CSV: {df_b_raw.shape}")
    print(f"Loaded Green CSV: {df_g_raw.shape}")

    # -------------------------------------------------------------------------
    # SECTION A: Blue Dataset Checks
    # -------------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("SECTION A: BLUE DATASET CHECKS")
    print("=" * 60)
    b_rows, b_cols = df_b_raw.shape
    b_meta = [c for c in META_COLS if c in df_b_raw.columns]
    b_spectral = [
        c for c in df_b_raw.columns
        if c not in META_COLS and str(c).replace('.', '').lstrip('-').isdigit()
    ]
    other_cols_b = [c for c in df_b_raw.columns if c not in b_meta and c not in b_spectral]
    
    print(f"Number of rows: {b_rows}")
    print(f"Number of total columns: {b_cols}")
    print(f"Number of spectral columns: {len(b_spectral)}")
    print(f"Spectral column range: '{b_spectral[0]}' to '{b_spectral[-1]}'")
    print(f"Metadata columns detected ({len(b_meta)}): {b_meta}")
    if other_cols_b:
        print(f"Other non-metadata / non-spectral columns: {other_cols_b}")
    else:
        print("Other columns: None (100% of columns accounted for)")
        
    print("\nMissing values in key Blue identifier columns:")
    for col in META_COLS:
        if col in df_b_raw.columns:
            n_missing = df_b_raw[col].isna().sum()
            print(f"  {col:<18}: {n_missing} nulls")
            
    print("\nBreakdown by source_experiment in Blue:")
    print(df_b_raw['source_experiment'].value_counts().to_dict())
    
    print("\nDuplicate checks in Blue dataset:")
    print(f"  Duplicate rows (exact all cols): {df_b_raw.duplicated().sum()}")
    print(f"  Duplicate 'image_name': {df_b_raw['image_name'].duplicated().sum()}")
    print(f"  Duplicate 'image_filepath': {df_b_raw['image_filepath'].duplicated().sum()}")

    # -------------------------------------------------------------------------
    # SECTION B: Green Dataset Checks
    # -------------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("SECTION B: GREEN DATASET CHECKS")
    print("=" * 60)
    g_rows, g_cols = df_g_raw.shape
    g_meta = [c for c in META_COLS if c in df_g_raw.columns]
    g_spectral = [
        c for c in df_g_raw.columns
        if c not in META_COLS and str(c).replace('.', '').lstrip('-').isdigit()
    ]
    other_cols_g = [c for c in df_g_raw.columns if c not in g_meta and c not in g_spectral]
    
    print(f"Number of rows: {g_rows}")
    print(f"Number of total columns: {g_cols}")
    print(f"Number of spectral columns: {len(g_spectral)}")
    print(f"Spectral column range: '{g_spectral[0]}' to '{g_spectral[-1]}'")
    print(f"Metadata columns detected ({len(g_meta)}): {g_meta}")
    if other_cols_g:
        print(f"Other non-metadata / non-spectral columns: {other_cols_g}")
    else:
        print("Other columns: None (100% of columns accounted for)")

    print("\nMissing values in key Green identifier columns:")
    for col in META_COLS:
        if col in df_g_raw.columns:
            n_missing = df_g_raw[col].isna().sum()
            print(f"  {col:<18}: {n_missing} nulls")
            
    print("\nBreakdown by source_experiment in Green:")
    print(df_g_raw['source_experiment'].value_counts().to_dict())

    print("\nDuplicate checks in Green dataset:")
    print(f"  Duplicate rows (exact all cols): {df_g_raw.duplicated().sum()}")
    print(f"  Duplicate 'image_name': {df_g_raw['image_name'].duplicated().sum()}")
    print(f"  Duplicate 'image_filepath': {df_g_raw['image_filepath'].duplicated().sum()}")

    # -------------------------------------------------------------------------
    # SECTION C: Alignment Key & B <-> G Matching
    # -------------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("SECTION C: B <-> G MATCHING & ALIGNMENT KEY")
    print("=" * 60)
    
    # Analyze observation identifiers in Field vs Screenhouse
    print("Sample field image_name in B:", df_b_raw[df_b_raw['source_experiment'] == 'field']['image_name'].head(3).tolist())
    print("Sample field image_name in G:", df_g_raw[df_g_raw['source_experiment'] == 'field']['image_name'].head(3).tolist())
    print("Sample screenhouse image_name in B:", df_b_raw[df_b_raw['source_experiment'] == 'screenhouse']['image_name'].head(3).tolist())
    print("Sample screenhouse image_name in G:", df_g_raw[df_g_raw['source_experiment'] == 'screenhouse']['image_name'].head(3).tolist())

    # Build join key
    # In field: B ends with 'b', G ends with 'g' -> strip trailing 'b'/'g'
    # In screenhouse: timestamp image_name is identical in B and G
    df_b = df_b_raw.copy()
    df_g = df_g_raw.copy()
    
    df_b['join_key'] = np.where(
        df_b['source_experiment'] == 'field',
        df_b['image_name'].astype(str).str[:-1],
        df_b['image_name'].astype(str)
    )
    df_g['join_key'] = np.where(
        df_g['source_experiment'] == 'field',
        df_g['image_name'].astype(str).str[:-1],
        df_g['image_name'].astype(str)
    )
    
    b_keys = set(df_b['join_key'])
    g_keys = set(df_g['join_key'])
    matched_keys = b_keys.intersection(g_keys)
    b_only = b_keys - g_keys
    g_only = g_keys - b_keys
    
    print(f"\nUnique join_keys in B: {len(b_keys)} (total B rows: {len(df_b)})")
    print(f"Unique join_keys in G: {len(g_keys)} (total G rows: {len(df_g)})")
    print(f"Duplicate join_keys in B: {df_b['join_key'].duplicated().sum()}")
    print(f"Duplicate join_keys in G: {df_g['join_key'].duplicated().sum()}")
    print(f"Matched join_keys between B and G: {len(matched_keys)}")
    print(f"B-only join_keys: {len(b_only)}")
    print(f"G-only join_keys: {len(g_only)}")

    if df_g['join_key'].duplicated().sum() > 0:
        dup_g = df_g[df_g['join_key'].duplicated(keep=False)]
        print(f"\nInvestigation of {len(dup_g)} duplicate rows in G:")
        print(dup_g[['join_key', 'source_experiment', 'week', 'plant', 'leaf', 'image_name', 'image_filepath']].head(10))

    if len(g_only) > 0:
        print(f"\nInvestigation of {len(g_only)} G-only keys:")
        g_only_df = df_g[df_g['join_key'].isin(g_only)]
        print(g_only_df[['join_key', 'source_experiment', 'week', 'variety', 'plant', 'leaf', 'image_name']].head(10))

    # Match Green to Blue
    df_g_keyed = df_g.drop_duplicates(subset=['join_key']).set_index('join_key')
    df_aligned = df_b[df_b['join_key'].isin(df_g_keyed.index)].copy().reset_index(drop=True)
    df_g_matched = df_g_keyed.loc[df_aligned['join_key']].reset_index()

    print(f"\nFinal Matched Dataset Counts:")
    print(f"  df_aligned (B): {len(df_aligned)} rows")
    print(f"  df_g_matched (G): {len(df_g_matched)} rows")
    print(f"  B spectral dimensions: ({len(df_aligned)}, {len(b_spectral)})")
    print(f"  G spectral dimensions: ({len(df_g_matched)}, {len(g_spectral)})")

    # Verify metadata consistency between matched B and G rows
    print("\nMetadata consistency verification between matched B and G:")
    for col in ['source_experiment', 'week', 'variety', 'plant', 'leaf', 'treatment_group']:
        mismatch_count = (df_aligned[col].astype(str) != df_g_matched[col].astype(str)).sum()
        print(f"  {col:<18} consistency: {'100% MATCH' if mismatch_count == 0 else f'MISMATCH ({mismatch_count} rows)'}")
        
    class_mismatch = (df_aligned['class'] != df_g_matched['class']).sum()
    print(f"  class consistency  : {len(df_aligned) - class_mismatch} / {len(df_aligned)} match ({class_mismatch} known conflict samples)")

    # -------------------------------------------------------------------------
    # SECTION D: Image Matching
    # -------------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("SECTION D: LEAF IMAGE MATCHING & DISK VERIFICATION")
    print("=" * 60)
    
    # Check physical images on disk
    class_folders = ['HLT', 'CBSD', 'CMD']
    disk_image_counts = {}
    all_disk_images = {}
    for cf in class_folders:
        folder_path = IMG_DIR / cf
        if folder_path.exists():
            files = list(folder_path.glob("*.jpg"))
            disk_image_counts[cf] = len(files)
            for f in files:
                all_disk_images[f.name] = str(f)
        else:
            disk_image_counts[cf] = 0
            
    print(f"Images physically present on disk in {IMG_DIR}:")
    for cf, count in disk_image_counts.items():
        print(f"  {cf:<6}: {count} files")
    print(f"  Total images on disk: {len(all_disk_images)}")
    
    # Map physical image paths for aligned dataset
    class_folder_map = {1: 'HLT', 2: 'CBSD', 3: 'CMD'}
    
    def resolve_image(row):
        fname = os.path.basename(str(row['image_filepath']))
        cls_folder = class_folder_map.get(int(row['class']), 'HLT')
        p = IMG_DIR / cls_folder / fname
        if p.exists():
            return str(p), True
        # Check all other folders
        if fname in all_disk_images:
            return all_disk_images[fname], True
        return "", False

    resolved_info = df_aligned.apply(resolve_image, axis=1)
    df_aligned['resolved_image_path'] = [x[0] for x in resolved_info]
    df_aligned['image_exists'] = [x[1] for x in resolved_info]
    
    n_valid_img = df_aligned['image_exists'].sum()
    n_missing_img = (~df_aligned['image_exists']).sum()
    n_unique_resolved_imgs = df_aligned['resolved_image_path'].nunique()
    
    print(f"\nAligned observation to image mapping:")
    print(f"  Observations with valid image on disk: {n_valid_img} / {len(df_aligned)} ({n_valid_img / len(df_aligned) * 100:.2f}%)")
    print(f"  Observations without image on disk   : {n_missing_img}")
    print(f"  Unique image files matched           : {n_unique_resolved_imgs}")
    print(f"  One-to-one mapping verification      : {'EXACT 1-TO-1' if n_unique_resolved_imgs == len(df_aligned) else 'MULTIPLE OBS PER IMAGE'}")

    # Check image basename vs image_filepath basename
    df_aligned['img_basename'] = df_aligned['resolved_image_path'].apply(os.path.basename)
    df_aligned['expected_basename'] = df_aligned['image_filepath'].apply(lambda x: os.path.basename(str(x)))
    basename_match = (df_aligned['img_basename'] == df_aligned['expected_basename']).all()
    print(f"  Filename correspondence (image_filepath basename == disk basename): {'100% IDENTICAL' if basename_match else 'MISMATCH'}")

    # -------------------------------------------------------------------------
    # SECTION E: Critical Correctness Test (Sample Audit Table)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("SECTION E: CRITICAL CORRECTNESS TEST (AUDIT SAMPLES)")
    print("=" * 60)
    
    np.random.seed(42)
    sample_indices = np.random.choice(len(df_aligned), size=12, replace=False)
    sample_indices.sort()
    
    audit_rows = []
    for idx in sample_indices:
        row_b = df_aligned.iloc[idx]
        row_g = df_g_matched.iloc[idx]
        
        # Check B and G metadata match
        b_meta_tuple = (row_b['source_experiment'], row_b['week'], row_b['variety'], row_b['plant'], row_b['leaf'])
        g_meta_tuple = (row_g['source_experiment'], row_g['week'], row_g['variety'], row_g['plant'], row_g['leaf'])
        meta_match = (b_meta_tuple == g_meta_tuple)
        
        audit_rows.append({
            'join_key': row_b['join_key'],
            'exp': row_b['source_experiment'],
            'class': row_b['class'],
            'week': row_b['week'],
            'variety': row_b['variety'],
            'plant': row_b['plant'],
            'leaf': row_b['leaf'],
            'image_name_b': row_b['image_name'],
            'image_name_g': row_g['image_name'],
            'image_filename': row_b['img_basename'],
            'B_spec_len': len(b_spectral),
            'G_spec_len': len(g_spectral),
            'B_G_meta_match': meta_match,
            'image_exists': row_b['image_exists']
        })
        
    df_audit = pd.DataFrame(audit_rows)
    print(df_audit.to_string(index=False))

    # Algorithmic verification across entire 7,685 rows
    all_b_meta = df_aligned[['source_experiment', 'week', 'variety', 'plant', 'leaf']].values
    all_g_meta = df_g_matched[['source_experiment', 'week', 'variety', 'plant', 'leaf']].values
    all_meta_match = (all_b_meta == all_g_meta).all()
    print(f"\nAlgorithmic check across ALL {len(df_aligned)} rows:")
    print(f"  1. 100% B and G identifying metadata (exp, week, var, plant, leaf) match: {all_meta_match}")
    print(f"  2. 100% of observations have valid disk images: {(df_aligned['image_exists']).all()}")
    print(f"  3. 100% of B spectral feature vectors have length 3,648: {len(b_spectral) == 3648}")
    print(f"  4. 100% of G spectral feature vectors have length 3,648: {len(g_spectral) == 3648}")
    print(f"  5. 1-to-1 unique mapping (no accidental cross-pairing): {df_aligned['join_key'].nunique() == len(df_aligned)}")

    # -------------------------------------------------------------------------
    # SECTION F: Mismatch Diagnostics (30 Extra Rows in G)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("SECTION F: MISMATCH DIAGNOSIS (THE 30 ROWS DIFFERENCE)")
    print("=" * 60)
    print(f"Blue total rows : {len(df_b_raw)}")
    print(f"Green total rows: {len(df_g_raw)}")
    print(f"Difference      : {len(df_g_raw) - len(df_b_raw)} rows")
    
    # Are the extra 30 rows duplicate keys or new samples?
    dup_g_mask = df_g['join_key'].duplicated(keep=False)
    dup_g_count = dup_g_mask.sum()
    print(f"Duplicate join_keys in G: {dup_g_count} rows ({df_g['join_key'].duplicated().sum()} extra rows)")
    
    if dup_g_count > 0:
        dup_keys = df_g[df_g['join_key'].duplicated()]['join_key'].unique()
        print(f"Number of unique duplicated join_keys in G: {len(dup_keys)}")
        print(f"Sample duplicated keys in G: {dup_keys[:5]}")
        print("\nExamine a sample duplicated key in G:")
        sample_dup = df_g[df_g['join_key'] == dup_keys[0]]
        print(sample_dup[['join_key', 'source_experiment', 'week', 'plant', 'leaf', 'image_name', 'image_filepath']])
        
        # Check if B also has these keys:
        b_has_sample = df_b[df_b['join_key'] == dup_keys[0]]
        print(f"Does B contain this key? {len(b_has_sample)} row(s)")
        print(b_has_sample[['join_key', 'source_experiment', 'week', 'plant', 'leaf', 'image_name', 'image_filepath']])
        
    print("\n" + "=" * 80)
    print("STEP 1 AUDIT COMPLETE")
    print("=" * 80)

if __name__ == "__main__":
    run_step1_audit()
