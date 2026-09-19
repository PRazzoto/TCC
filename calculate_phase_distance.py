# calculate_phase_distance.py
import numpy as np

def _unit(Z, epsilon=1e-10):
    return Z / np.maximum(np.abs(Z), epsilon)

def calculate_phase_distance(R_c):
    sum_t = np.sum(R_c, axis=0)
    mu = _unit(sum_t)
    
    mu_expanded = np.expand_dims(mu, axis=0)
    
    D = np.abs(R_c * np.conj(mu_expanded) - 1.0)
    return D