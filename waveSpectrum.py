import numpy as np

def jonswap(Hs: float, Tp: float, df: float, fHighcut: float = 0.5, gammaJS: float = 3.3) -> np.ndarray:
    fp = 1/Tp
    sigmaBelowFp, sigmaAboveFp = 0.07, 0.09

    f = np.arange(df, fHighcut, df)
    sigma = np.ones_like(f)

    sigma[f <= fp] = sigmaBelowFp
    sigma[f > fp] = sigmaAboveFp

    S = 0.3125 * Hs**2 * Tp * (f / fp) ** (-5) * np.exp(-1.25 * (f / fp)**(-4)) * \
          (1 - 0.287 * np.log(gammaJS)) * gammaJS ** (np.exp(-0.5 * (((f /fp) - 1) / sigma)**2))
    
    a = np.sqrt(2 * df * S)
    return f, a, S