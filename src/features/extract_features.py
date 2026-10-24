"""
src/features/extract_features.py

Feature extraction transformers and representations for cassava disease detection.

Provides:
1. Baseline: Full-Spectrum SNV representation (3,648 channels per channel, independent SNV).
2. Leading Candidate: Leakage-safe Supervised PLS-DA (20 components fit strictly per fold).
3. Leading Candidate for Known Domains: Domain-Specific Centered SNV transformer.
4. Vision Branch: Bio-visual feature extractor operating on letterbox-padded images.
5. Multimodal Concatenation: Fuses finalized spectral and visual representations.
"""

from typing import Tuple, Optional, Dict, List
import cv2
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cross_decomposition import PLSRegression

from src.utils.helpers import get_logger

logger = get_logger(__name__)


class PLSDATransformer(BaseEstimator, TransformerMixin):
    """Supervised Partial Least Squares Discriminant Analysis (PLS-DA) Transformer.

    Fits strictly inside each training fold (zero data leakage) to project collinear
    spectral channels onto latent variables maximizing covariance with disease classes.

    Properties:
    - Encodes discrete classes as one-hot indicators during fitting.
    - Extracts latent score vectors via PLS x_rotations_ matrix.
    - Yields 20 dense latent features from 3,648+ raw channels.
    """

    def __init__(self, n_components: int = 20):
        self.n_components = n_components
        self.pls = None
        self.classes_ = None

    def fit(self, X: np.ndarray, y: np.ndarray):
        """Fit PLS-DA model on training fold spectra and labels.

        Args:
            X: Training spectral matrix of shape (n_samples, n_features).
            y: Integer class labels (1, 2, 3).

        Returns:
            self
        """
        self.classes_ = np.unique(y)
        # One-hot encode targets for multi-class PLS-DA
        Y_onehot = np.zeros((len(y), len(self.classes_)), dtype=np.float32)
        for idx, cls in enumerate(self.classes_):
            Y_onehot[y == cls, idx] = 1.0

        self.pls = PLSRegression(n_components=self.n_components, scale=True, max_iter=300)
        self.pls.fit(X, Y_onehot)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Project spectra onto the learned latent subspace.

        Args:
            X: Spectral matrix of shape (n_samples, n_features).

        Returns:
            Latent component matrix of shape (n_samples, n_components).
        """
        if self.pls is None:
            raise RuntimeError("PLSDATransformer must be fitted before transforming.")
        return self.pls.transform(X)


class DomainCenteredSNVTransformer(BaseEstimator, TransformerMixin):
    """Domain-Specific Centered SNV Transformer for Known-Domain Deployments.

    Aligns field and screenhouse spectral manifolds by subtracting the domain-specific
    mean spectrum computed strictly from the training fold:
        x_centered = x - mu_domain(train)

    Properties:
    - Fit on training fold only (zero leakage).
    - Requires domain indicator ('field' vs. 'screenhouse') at transform time.
    """

    def __init__(self):
        self.domain_means_: Dict[str, np.ndarray] = {}
        self.global_mean_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray, domain_labels: np.ndarray):
        """Compute mean spectrum per domain on training fold.

        Args:
            X: SNV-normalized spectral matrix (n_samples, n_features).
            domain_labels: Array of domain strings ('field' or 'screenhouse').

        Returns:
            self
        """
        self.domain_means_ = {}
        self.global_mean_ = np.mean(X, axis=0)

        for dom in np.unique(domain_labels):
            mask = (domain_labels == dom)
            self.domain_means_[dom] = np.mean(X[mask], axis=0)
        return self

    def transform(self, X: np.ndarray, domain_labels: np.ndarray) -> np.ndarray:
        """Subtract domain mean from each sample according to its domain label.

        Args:
            X: Spectral matrix (n_samples, n_features).
            domain_labels: Array of domain strings.

        Returns:
            Domain-centered spectral matrix.
        """
        X_out = np.zeros_like(X)
        for i, dom in enumerate(domain_labels):
            mean_vec = self.domain_means_.get(dom, self.global_mean_)
            X_out[i] = X[i] - mean_vec
        return X_out


def extract_visual_descriptors(letterboxed_rgb: np.ndarray) -> np.ndarray:
    """Extract bio-visual color moments and texture descriptors from letterboxed image.

    Features extracted (56 dimensions total):
    1. HSV color moments and histograms: mean, std, skewness across H, S, V channels.
    2. CIE-Lab color moments: capturing yellowing (b* channel) and lightness (L*).
    3. Sobel gradient textures: edge magnitude distribution across leaf surface.

    Args:
        letterboxed_rgb: Preprocessed RGB image of shape (H, W, 3).

    Returns:
        1D feature vector of length 56.
    """
    # Exclude black padding pixels when computing moments
    mask = np.any(letterboxed_rgb > 0, axis=-1)
    if not np.any(mask):
        return np.zeros(56, dtype=np.float32)

    features = []

    # 1. RGB moments on non-padding pixels
    for c in range(3):
        vals = letterboxed_rgb[..., c][mask].astype(np.float32)
        m = np.mean(vals)
        s = np.std(vals)
        skew = np.mean(((vals - m) / (s + 1e-6)) ** 3)
        features.extend([m, s, skew])

    # 2. HSV color distribution
    hsv = cv2.cvtColor(letterboxed_rgb, cv2.COLOR_RGB2HSV)
    for c in range(3):
        vals = hsv[..., c][mask].astype(np.float32)
        m = np.mean(vals)
        s = np.std(vals)
        skew = np.mean(((vals - m) / (s + 1e-6)) ** 3)
        features.extend([m, s, skew])

    # 3. Lab color space (critical for chlorosis: b* measures blue-yellow axis)
    lab = cv2.cvtColor(letterboxed_rgb, cv2.COLOR_RGB2Lab)
    for c in range(3):
        vals = lab[..., c][mask].astype(np.float32)
        m = np.mean(vals)
        s = np.std(vals)
        skew = np.mean(((vals - m) / (s + 1e-6)) ** 3)
        features.extend([m, s, skew])

    # 4. Color Histograms (16 bins per channel in HSV)
    h_hist, _ = np.histogram(hsv[..., 0][mask], bins=10, range=(0, 180), density=True)
    s_hist, _ = np.histogram(hsv[..., 1][mask], bins=10, range=(0, 256), density=True)
    features.extend(h_hist)
    features.extend(s_hist)

    # 5. Sobel Texture Gradients on grayscale
    gray = cv2.cvtColor(letterboxed_rgb, cv2.COLOR_RGB2GRAY)
    sobelx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    sobely = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(sobelx**2 + sobely**2)
    mag_vals = mag[mask]
    features.extend([
        np.mean(mag_vals),
        np.std(mag_vals),
        np.percentile(mag_vals, 75) - np.percentile(mag_vals, 25),
        np.max(mag_vals),
        np.mean(sobelx[mask]),
        np.mean(sobely[mask]),
        np.std(sobelx[mask]),
        np.std(sobely[mask]),
        np.percentile(mag_vals, 90)
    ])

    return np.array(features[:56], dtype=np.float32)


VISUAL_FEATURE_NAMES_56: List[str] = [
    # 1. RGB moments (3 channels x 3 stats = 9)
    "rgb_r_mean",
    "rgb_r_std",
    "rgb_r_skew",
    "rgb_g_mean",
    "rgb_g_std",
    "rgb_g_skew",
    "rgb_b_mean",
    "rgb_b_std",
    "rgb_b_skew",
    # 2. HSV moments (3 channels x 3 stats = 9)
    "hsv_h_mean",
    "hsv_h_std",
    "hsv_h_skew",
    "hsv_s_mean",
    "hsv_s_std",
    "hsv_s_skew",
    "hsv_v_mean",
    "hsv_v_std",
    "hsv_v_skew",
    # 3. Lab moments (3 channels x 3 stats = 9)
    "lab_l_mean",
    "lab_l_std",
    "lab_l_skew",
    "lab_a_mean",
    "lab_a_std",
    "lab_a_skew",
    "lab_b_mean",
    "lab_b_std",
    "lab_b_skew",
    # 4. Color Histograms (10 bins H + 10 bins S = 20)
    "hsv_h_hist_bin_0",
    "hsv_h_hist_bin_1",
    "hsv_h_hist_bin_2",
    "hsv_h_hist_bin_3",
    "hsv_h_hist_bin_4",
    "hsv_h_hist_bin_5",
    "hsv_h_hist_bin_6",
    "hsv_h_hist_bin_7",
    "hsv_h_hist_bin_8",
    "hsv_h_hist_bin_9",
    "hsv_s_hist_bin_0",
    "hsv_s_hist_bin_1",
    "hsv_s_hist_bin_2",
    "hsv_s_hist_bin_3",
    "hsv_s_hist_bin_4",
    "hsv_s_hist_bin_5",
    "hsv_s_hist_bin_6",
    "hsv_s_hist_bin_7",
    "hsv_s_hist_bin_8",
    "hsv_s_hist_bin_9",
    # 5. Sobel Texture Gradients on leaf surface (9)
    "sobel_mag_mean",
    "sobel_mag_std",
    "sobel_mag_iqr",
    "sobel_mag_max",
    "sobel_dx_mean",
    "sobel_dy_mean",
    "sobel_dx_std",
    "sobel_dy_std",
    "sobel_mag_p90",
]


def get_visual_feature_names() -> List[str]:
    """Return the list of exactly 56 locked handcrafted visual descriptor names."""
    return list(VISUAL_FEATURE_NAMES_56)

