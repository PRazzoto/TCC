import numpy as np
from scipy.signal import butter, sosfiltfilt


def apply_lowpass_filter(matrix_3d, duration_seconds=3.0):
    T = matrix_3d.shape[0]
    fs = T / duration_seconds

    fc = min(60, 0.45 * fs)
    sos = butter(4, fc, btype='low', fs=fs, output='sos')

    filtered = sosfiltfilt(sos, matrix_3d, axis=0)
    return filtered


def apply_filter_and_aggregate(matrix_3d, duration_seconds=3.0):
    filtered = apply_lowpass_filter(matrix_3d, duration_seconds=duration_seconds)
    aggregated = np.median(filtered, axis=2)
    return aggregated