import numpy as np
from scipy.optimize import fsolve



def get_wave_length(omega, h: float, g: float = 9.81):

    def dispersion_relation(k: float, omega: float, h: float, g=9.81) -> float:
        return g*k * np.tanh(k*h) - omega**2
    
    k_list = []
    # omega = np.atleast_1d(omega)
    omega = omega.squeeze()
    # We need an initial guess
    for ome in omega:
        k0 = ome**2 / g
        root = fsolve(dispersion_relation, k0, args=(ome, h, g))
        k_list.append(root[0])

    return np.array(k_list)
