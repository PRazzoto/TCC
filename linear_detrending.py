from scipy.signal import detrend

def linear_detrending(A):
    return detrend(A, axis=0, type='linear')