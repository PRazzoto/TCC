import numpy as np

def mad_clipping(A, threshold=6.0):
    medians = np.nanmedian(A, axis=0)
    abs_dev = np.abs(A - medians)
    mad = np.nanmedian(abs_dev, axis=0)
    
    lower_bound = medians - (threshold * mad)
    upper_bound = medians + (threshold * mad)
    
    return np.clip(A, lower_bound, upper_bound)