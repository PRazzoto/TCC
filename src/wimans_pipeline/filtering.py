from __future__ import annotations

import numpy as np
from scipy.signal import butter, filtfilt


def lowpass_filter(
    signals: np.ndarray,
    sampling_rate_hz: float,
    cutoff_hz: float = 10.0,
    order: int = 4,
) -> np.ndarray:
    """Apply a zero-phase Butterworth low-pass filter to 1D or 2D signals."""
    if sampling_rate_hz <= 0:
        raise ValueError("sampling_rate_hz must be positive")
    if cutoff_hz <= 0:
        raise ValueError("cutoff_hz must be positive")

    nyquist_hz = 0.5 * sampling_rate_hz
    if cutoff_hz >= nyquist_hz:
        raise ValueError("cutoff_hz must be lower than the Nyquist frequency")

    data = np.asarray(signals)
    normal_cutoff = cutoff_hz / nyquist_hz
    b, a = butter(order, normal_cutoff, btype="low", analog=False)

    if data.ndim == 1:
        return filtfilt(b, a, data)
    if data.ndim == 2:
        return np.column_stack([filtfilt(b, a, data[:, index]) for index in range(data.shape[1])])
    raise ValueError("signals must be a 1D or 2D array")
