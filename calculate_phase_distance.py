import numpy as np

from project_unit_circle import project_unit_circle

def calculate_phase_distance(R_c):
    mu = project_unit_circle(np.sum(R_c, axis=0))
    return np.abs(R_c * np.conj(np.expand_dims(mu, axis=0)) - 1.0)