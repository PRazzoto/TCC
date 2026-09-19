import os
import numpy as np

from constants import CACHE_FILE, N_FEATURES_ESPERADO


def load_feature_cache(limit):
    if limit or not os.path.exists(CACHE_FILE): return None

    cached_data = np.load(CACHE_FILE, allow_pickle=True)
    cached_features = cached_data['X']
    cached_valid_indices = cached_data['valid_indices']

    has_expected_shape = (cached_features.ndim == 2 and cached_features.shape[1] == N_FEATURES_ESPERADO)
    if has_expected_shape: return cached_features, cached_valid_indices

    return None


def save_feature_cache(features, valid_indices):
    os.makedirs(os.path.dirname(CACHE_FILE), exist_ok=True)
    np.savez(CACHE_FILE, X=features, valid_indices=valid_indices)