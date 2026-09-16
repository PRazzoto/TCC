# calculate_phase_distance.py
import numpy as np

def _unit(Z, epsilon=1e-10):
    return Z / np.maximum(np.abs(Z), epsilon)

def calculate_phase_distance(R_c):
    """
    mu[i,j,k] = unit(sum_t R_c[t,i,j,k])
    D[t,i,j,k] = |R_c[t,i,j,k] * conj(mu[i,j,k]) - 1|
    Retorna a matriz de fase D purificada (valores reais entre 0 e 2)
    """
    # Soma ao longo do tempo (eixo 0) para encontrar a assinatura estática
    sum_t = np.sum(R_c, axis=0)
    mu = _unit(sum_t)
    
    # Expande o tempo para subtrair a matriz original
    mu_expanded = np.expand_dims(mu, axis=0)
    
    # A métrica final é um valor Real representando movimento lento
    D = np.abs(R_c * np.conj(mu_expanded) - 1.0)
    return D