"""
src/features/extract_features.py

Feature engineering and extraction pipeline for cassava disease detection.
Implementation to be added once preprocessing is complete and the dataset
structure is confirmed.
"""


def extract(processed_data):
    """Extract features from preprocessed data.

    Possible approaches (to be decided after data exploration):
      - Handcrafted descriptors (HOG, LBP, colour histograms)
      - Spectral indices (NDVI, NDRE, etc.)
      - Deep feature embeddings (CNN backbone)

    Args:
        processed_data: Output of the preprocessing pipeline.

    Returns:
        Feature matrix or tensor (type TBD).
    """
    raise NotImplementedError("extract: implementation pending.")


def save_features(features, output_dir: str):
    """Persist extracted features to disk.

    Args:
        features: Feature matrix or tensor.
        output_dir: Target directory (maps to data/features/).
    """
    raise NotImplementedError("save_features: implementation pending.")
