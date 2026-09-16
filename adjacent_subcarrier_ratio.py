import numpy as np

def adjacent_subcarrier_ratio(U):
    R = np.ones_like(U, dtype=np.complex128)
    R[..., 1:] = U[..., 1:] * np.conj(U[..., :-1])
    return R