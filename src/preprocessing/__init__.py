"""
src/preprocessing/__init__.py
Exposes the public API of the preprocessing subpackage.
"""

from src.preprocessing.preprocess import (
    load_and_align_datasets,
    resolve_label_conflicts,
    snv,
    apply_snv,
    letterbox_image,
    get_early_stage_mask,
    create_plant_grouped_splits,
    load_fold_assignments,
    META_COLS,
    CONFLICT_IMAGE_NAMES
)

__all__ = [
    "load_and_align_datasets",
    "resolve_label_conflicts",
    "snv",
    "apply_snv",
    "letterbox_image",
    "get_early_stage_mask",
    "create_plant_grouped_splits",
    "load_fold_assignments",
    "META_COLS",
    "CONFLICT_IMAGE_NAMES"
]
