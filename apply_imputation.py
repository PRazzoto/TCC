import numpy as np
import warnings

def apply_imputation(A):
    A = np.array(A, dtype=float) 
    
    invalid_mask = ~np.isfinite(A) | (A <= 0)
    A[invalid_mask] = np.nan
    
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        medians = np.nanmedian(A, axis=0)
    
    nan_indices = np.where(np.isnan(A))
    if len(nan_indices[0]) > 0:
        medians_broadcasted = np.broadcast_to(medians, A.shape)
        A[nan_indices] = medians_broadcasted[nan_indices]
        
    A = np.nan_to_num(A, nan=0.0)
    return A