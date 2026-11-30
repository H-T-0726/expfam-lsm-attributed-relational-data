"""Deterministic (no RNG) check of D4 and of the loading-information mismatch.

For eta = f'z, z ~ N(0, I_K): eta ~ N(0, s^2), s^2 = ||f||^2.
z-information of column l: A''(f'z) f f' / phi  ->  E = c f f'.
Loading-information of column l: A''(f'z) z z' / phi -> E = a I + b f f'/s^2 (by symmetry).
"""
import numpy as np
from scipy import integrate
from scipy.special import expit

sig_p = lambda e: expit(e) * (1 - expit(e))
pdf = lambda e, s: np.exp(-e**2 / (2 * s * s)) / np.sqrt(2 * np.pi * s * s)
x, w = np.polynomial.hermite_e.hermegauss(200)  # probabilists' GH: weight exp(-x^2/2)
w = w / np.sqrt(2 * np.pi)
for s2 in (0.3, 0.5, 1.0, 2.0):
    s = np.sqrt(s2)
    cb_gh = float(np.sum(w * sig_p(s * x)))
    cb_q = integrate.quad(lambda e: sig_p(e) * pdf(e, s), -np.inf, np.inf, epsabs=1e-14, epsrel=1e-12)[0]
    cp_an = np.exp(s2 / 2)
    cp_q = integrate.quad(lambda e: np.exp(e) * pdf(e, s), -40 * s, 40 * s, epsabs=1e-14, epsrel=1e-12)[0]
    # loading information along f (component u = f'z/s): E[A''(s u) u^2]; orthogonal: E[A''(s u)]
    pb_par = float(np.sum(w * sig_p(s * x) * x**2)); pb_perp = cb_gh
    pp_par = float(np.sum(w * np.exp(s * x) * x**2)); pp_perp = cp_an
    print(f"s2={s2}: Bern c GH {cb_gh:.12f} quad {cb_q:.12f} |d|={abs(cb_gh-cb_q):.1e}; "
          f"Pois c exact {cp_an:.12f} quad {cp_q:.12f} |d|={abs(cp_an-cp_q):.1e}")
    print(f"        loading-info parallel/perp: Bern {pb_par/pb_perp:.4f}, Pois {pp_par/pp_perp:.4f} "
          f"(exact Pois 1+s2 = {1+s2:.4f}), Gaussian 1.0000")
