import numpy as np

def project_unit_circle(H, epsilon=1e-10):
    magnitude = np.abs(H)
    magnitude_safe = np.maximum(magnitude, epsilon)
    U = H / magnitude_safe
    return U