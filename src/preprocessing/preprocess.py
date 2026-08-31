"""
src/preprocessing/preprocess.py

Data cleaning and preprocessing pipeline for cassava disease detection.
Implementation to be added once the dataset structure is confirmed.
"""


def load_raw_data(raw_dir: str):
    """Load raw data from the specified directory.

    Args:
        raw_dir: Path to the raw dataset directory.

    Returns:
        Loaded data object (type TBD based on dataset format).
    """
    raise NotImplementedError("load_raw_data: implementation pending.")


def preprocess(data):
    """Apply preprocessing steps to the raw data.

    Steps may include resizing, normalisation, noise removal, etc.
    Exact pipeline to be determined once the dataset is analysed.

    Args:
        data: Raw data object returned by load_raw_data().

    Returns:
        Preprocessed data ready for feature extraction.
    """
    raise NotImplementedError("preprocess: implementation pending.")


def save_processed(data, output_dir: str):
    """Persist preprocessed data to disk.

    Args:
        data: Preprocessed data object.
        output_dir: Target directory (maps to data/processed/).
    """
    raise NotImplementedError("save_processed: implementation pending.")
