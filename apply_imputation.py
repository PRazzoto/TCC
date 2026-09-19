import numpy as np


def apply_imputation(amplitudes):
    amplitudes = np.array(amplitudes, dtype=float)

    invalid_samples = ~np.isfinite(amplitudes) | (amplitudes <= 0)
    amplitudes[invalid_samples] = np.nan

    median_per_column = np.nanmedian(amplitudes, axis=0)

    imputed = np.where(np.isnan(amplitudes), median_per_column, amplitudes)

    return np.nan_to_num(imputed, nan=0.0)