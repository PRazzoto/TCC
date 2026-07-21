from __future__ import annotations

import numpy as np
from sklearn.decomposition import FastICA, PCA


def separate_sources(
    data: np.ndarray,
    method: str = "ica",
    n_components: int = 3,
    random_state: int = 42,
) -> np.ndarray:
    """Separate CSI amplitude streams using PCA or FastICA."""
    if n_components <= 0:
        raise ValueError("n_components must be positive")

    normalized_method = method.lower()
    if normalized_method == "ica":
        model = FastICA(n_components=n_components, random_state=random_state)
    elif normalized_method == "pca":
        model = PCA(n_components=n_components)
    else:
        raise ValueError("method must be either 'ica' or 'pca'")

    return model.fit_transform(data)
