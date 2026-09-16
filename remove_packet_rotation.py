# remove_packet_rotation.py
import numpy as np

def _unit(Z, epsilon=1e-10):
    return Z / np.maximum(np.abs(Z), epsilon)

def remove_packet_rotation(R):
    sum_k = np.sum(R, axis=-1)
    c = _unit(sum_k)
    
    c_expanded = np.expand_dims(c, axis=-1)
    R_c = R * np.conj(c_expanded)
    return R_c