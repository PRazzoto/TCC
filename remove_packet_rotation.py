import numpy as np

from project_unit_circle import project_unit_circle

def remove_packet_rotation(R):
    c = project_unit_circle(np.sum(R, axis=-1))
    return R * np.conj(np.expand_dims(c, axis=-1))