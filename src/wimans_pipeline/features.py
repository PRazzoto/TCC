from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class WindowFeatures:
    features: np.ndarray
    centers: np.ndarray
    names: tuple[str, ...]


def extract_window_features(
    signal: np.ndarray,
    window_size: int = 50,
    step: int = 25,
) -> WindowFeatures:
    """Extract basic temporal statistics from a 1D signal."""
    if window_size <= 0:
        raise ValueError("window_size must be positive")
    if step <= 0:
        raise ValueError("step must be positive")

    values = np.asarray(signal)
    if values.ndim != 1:
        raise ValueError("signal must be one-dimensional")

    feature_rows: list[list[float]] = []
    centers: list[float] = []

    for start in range(0, len(values) - window_size + 1, step):
        window = values[start : start + window_size]
        feature_rows.append(
            [
                float(np.mean(window)),
                float(np.std(window)),
                float(np.min(window)),
                float(np.max(window)),
                float(np.ptp(window)),
                float(np.mean(np.abs(np.diff(window)))),
            ]
        )
        centers.append(start + window_size / 2)

    if not feature_rows:
        raise ValueError("signal is shorter than the requested window_size")

    return WindowFeatures(
        features=np.asarray(feature_rows),
        centers=np.asarray(centers),
        names=("mean", "std", "min", "max", "range", "mean_abs_diff"),
    )
