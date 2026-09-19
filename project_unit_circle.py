import numpy as np


def project_unit_circle(Z, epsilon=1e-10):
    return Z / np.maximum(np.abs(Z), epsilon)