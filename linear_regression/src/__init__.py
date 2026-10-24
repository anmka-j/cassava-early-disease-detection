"""
Linear Regression (Tier-1 Multimodal Logistic Regression Baseline) Package.

Components:
- Spectral branch: 7,296 SNV features -> 20 PLS-DA latent variables.
- Vision branch: 384x384 letterbox image -> 56 handcrafted visual descriptors.
- Multimodal early fusion: 76 continuous features.
- Classifier: Multinomial Logistic Regression (L2, max_iter=300, random_state=42).
- Validation: 5-fold StratifiedGroupKFold grouped strictly by 60 physical plants.
"""
