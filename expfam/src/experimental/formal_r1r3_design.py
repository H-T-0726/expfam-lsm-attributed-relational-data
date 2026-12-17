"""FORMAL R1 / R3 (designed 2026-12-07, NOT executed): K_TRUE = 1..9 and d = 5..60 for the formal mu_x model.

Pure design functions (no inference).  Estimator = formal_model.fit_formal (unchanged, lineage E intercept, L = 10).

Generator (one rule for R1 and R3; every dataset is identified by (K_TRUE, rep) and shared by R1 and R3)
  z_i ~ N(0, I_K), n = 150
  Y (Bernoulli): y_ij ~ Bern(sigmoid(w0_K + w_K z_i^T z_j)), population mean edge probability 0.20.
      (w0_K, w_K) solve  density = 0.20  and  per-direction Y information  I_Y(K) = target, where
      I_Y = w^2 (n - 1) E[A''(w0 + w z^T z') z'_1^2]   (one node's Y precision along one latent direction).
      regime I (primary): target = I_Y(K_REF = 3, w = 1, w0 = fair_x_design.calibration(3))  -> same at every K
      regime T (sensitivity): target * K_REF / K  (total Y information fixed)
      At K = K_REF both regimes return exactly (w0 = fair_x_design.calibration(3)['w0'], w = 1), i.e. the
      B2 / N-SENS Y rule.
  X: d columns, column c has family f_c, intercept mu_c, loading f_c = s_c u_c with ||u_c|| = 1:
      U = equal-norm tight frame (U^T U = (d/K) I) if d >= K, else orthonormal rows (U^T U = projection, rank d).
      s_c solves E_z[A''(mu_c + s z_1)] s^2 / phi_c = t (expected information of one column, exact 1-D integral).
      Then the population X information is J_X = t (d / K) I_K (d >= K) or t * P_d (d < K).
      R1 (d = 15): regime I  t = KAPPA K / 15  -> J_X = KAPPA I_K  (per-direction X information fixed)
                   regime T  t = KAPPA K_REF / 15  -> J_X = KAPPA (K_REF / K) I_K  (total X information fixed)
      R3 mode A (per-column information fixed):  t = KAPPA K / 15  (J_X grows with d: KAPPA d / 15 per direction)
      R3 mode B (total X information fixed):     t = KAPPA K / d   (J_X = KAPPA I_K for d >= K; trace KAPPA K else)
      At d = 15 modes A and B coincide and equal R1 regime I.
  X sets: P = all Poisson, G = all Gaussian (sigma 1), B = all Bernoulli, M = cyclic B, P, G, B, P, G, ...
      mu: per family within a set, midpoints of n_f equal strata of the family range (FAM_RANGE as B2), assigned in
      column order.  Each d gets its own stratified set (no nesting), so the mean / spread of mu and the per-column
      information do not depend on which columns are 'added' (avoids the FORMAL-MAIN B1 column-selection confound).
  Common random numbers: Y uses one uniform matrix per dataset; each X set uses one uniform / normal matrix per
      (dataset, set, d), independent of the regime / mode, so I vs T and A vs B are paired comparisons.

Seeds: dataset seed = NEW_BASE + 1000 K + rep (new, disjoint from all stored seeds; tested).  init / MC seeds follow
k_exp2_design (init_seed(ds, t), mc_seed(ds, t)), independent of the candidate K.
"""
from __future__ import annotations

import math
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, gammaln
from scipy.stats import poisson as _poisson

_HERE = Path(__file__).parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import fair_x_design as fd  # noqa: E402
import formal_robust_design as rd  # noqa: E402  (a2, phi, expected_info, solve_scale, FAM_RANGE, KAPPA, S_MAX)
import k_exp2_design as kd  # noqa: E402

DESIGN_VERSION = "formal-r1r3-v1"
NEW_BASE = 80_261_208_000
N = 150
KAPPA = rd.KAPPA                     # 2.0, as B2 / N-SENS
K_REF = 3
D_R1 = 15
DENSITY = 0.20
INITS = (0, 1)
REPS = tuple(range(10))
_B, _P, _G = "bernoulli", "poisson", "gaussian"
SET_CODE = {"P": 1, "G": 2, "B": 3, "M": 4}
SIGMA_G = rd.SIGMA_G

R1_K = tuple(range(1, 10))
R1A_ITER = 40
R1B_ITER = 20
R1B_SNAPSHOTS = (10,)
R1B_HALF_WIDTH = 3                   # candidates max(1, K - 3) .. K + 3
R1A_ARMS_I = ("P-COR", "P-FG", "M-COR", "M-FG", "YO")
R1A_ARMS_T = ("P-COR", "P-FG", "YO")
R1A_T_K = (1, 5, 9)
R1B_CELLS = (("I", "P", "correct", R1_K), ("I", "P", "gaussian", R1_K), ("I", "M", "correct", (2, 5, 8)),
             ("T", "P", "correct", (5, 9)))
R3_K = (3, 7)
R3_D = (5, 10, 15, 30, 60)
R3_ITER = 40
R3_ARMS_A = ("G-COR", "B-COR", "B-FG", "P-COR", "P-FG", "M-COR", "M-FG")
R3_ARMS_B = ("P-COR", "P-FG", "M-COR", "M-FG")
R3_B_D = (5, 10, 30, 60)
CAPS = {"R1A": 1100, "R1B": 3000, "R3": 1950, "PILOT": 40}
TIE_TOL = 1e-9


# --------------------------------------------------------------------------------------------- Y calibration
def _y_moments(k: int, w0: float, w: float, n_r: int = 160, n_xi: int = 160) -> tuple[float, float]:
    """(density, E[A''(w0 + w s) z'_1^2]) with s = z^T z', z, z' ~ N(0, I_k) independent.

    Given z', s ~ N(0, r) with r = |z'|^2 ~ chi2_k and E[z'_1^2 | r] = r / k.  Gauss-Laguerre in r (generalised,
    alpha = k/2 - 1 after r = 2u) times Gauss-Hermite in xi."""
    from scipy.special import roots_genlaguerre, roots_hermitenorm
    u, wu = roots_genlaguerre(n_r, k / 2.0 - 1.0)
    wu = wu / math.exp(gammaln(k / 2.0))
    r = 2.0 * u
    xi, wx = roots_hermitenorm(n_xi)
    wx = wx / math.sqrt(2 * math.pi)
    eta = w0 + w * np.sqrt(r)[:, None] * xi[None, :]
    p = expit(eta)
    dens = float(np.sum(wu[:, None] * wx[None, :] * p))
    info = float(np.sum(wu[:, None] * wx[None, :] * p * (1 - p) * (r / k)[:, None]))
    return dens, info


def _y_moments_grid(k: int, w0: float, w: float) -> tuple[float, float]:
    """Independent check: trapezoid in (v, xi) with r = v^2 (removes the chi2 singularity at 0 for K = 1)."""
    v = np.linspace(0.0, math.sqrt(120.0 + 8 * k), 8001)
    r = v * v
    jac = np.zeros_like(v)
    pos = v > 0
    logpdf = (k / 2 - 1) * np.log(r[pos]) - r[pos] / 2 - (k / 2) * math.log(2) - gammaln(k / 2)
    jac[pos] = np.exp(logpdf) * 2 * v[pos]
    if k == 1:
        jac[~pos] = 2.0 / math.sqrt(2 * math.pi)
    xi = np.linspace(-9, 9, 1801)
    px = np.exp(-xi ** 2 / 2) / math.sqrt(2 * math.pi)
    eta = w0 + w * v[:, None] * xi[None, :]
    p = expit(eta)
    inner_d = np.trapezoid(p * px[None, :], xi, axis=1)
    inner_i = np.trapezoid(p * (1 - p) * px[None, :], xi, axis=1)
    return float(np.trapezoid(jac * inner_d, v)), float(np.trapezoid(jac * inner_i * r / k, v))


def y_info(k: int, w0: float, w: float, n: int = N) -> float:
    return w * w * (n - 1) * _y_moments(k, w0, w)[1]


@lru_cache(maxsize=None)
def y_target(regime: str, k: int) -> float:
    ref = y_info(K_REF, float(fd.calibration(K_REF)["w0"]), 1.0)
    return ref if regime == "I" else ref * K_REF / k


@lru_cache(maxsize=None)
def y_calibration(regime: str, k: int) -> dict:
    """(w0, w) with density 0.20 and per-direction Y information = y_target; checked by an independent quadrature."""
    if k == K_REF:
        w0 = float(fd.calibration(K_REF)["w0"])
        w = 1.0
    else:
        target = y_target(regime, k)

        def w0_of(w):
            return brentq(lambda a: _y_moments(k, a, w)[0] - DENSITY, -40.0, 10.0, xtol=1e-14, rtol=1e-14)

        def g(w):
            return y_info(k, w0_of(w), w) - target
        grid = np.linspace(0.05, 4.0, 80)
        vals = np.array([g(x) for x in grid])
        top = int(np.argmax(vals))
        if vals[top] < 0:
            raise RuntimeError(f"Y information target not reachable (regime {regime}, K {k})")
        w = brentq(g, 0.05, grid[top], xtol=1e-13, rtol=1e-13)
        w0 = w0_of(w)
    d1, i1 = _y_moments(k, w0, w)
    d2, i2 = _y_moments_grid(k, w0, w)
    checks = {"density_quad": d1, "density_grid": d2, "info_quad": w * w * (N - 1) * i1,
              "info_grid": w * w * (N - 1) * i2, "target": y_target(regime, k)}
    if abs(d1 - d2) > 1e-6 or abs(i1 - i2) > 1e-5 * abs(i1) or (k != K_REF and abs(d1 - DENSITY) > 1e-10):
        raise RuntimeError(f"Y calibration checks disagree: {checks}")
    return {"w0": float(w0), "w": float(w), **checks}


# --------------------------------------------------------------------------------------------- X sets
def set_families(name: str, d: int) -> list[str]:
    if name == "M":
        return [(_B, _P, _G)[c % 3] for c in range(d)]
    return [{"P": _P, "G": _G, "B": _B}[name]] * d


def column_target(study: str, k: int, d: int, regime: str = "I") -> float:
    """Expected information t of one column (see module docstring)."""
    if study == "R1":
        return KAPPA * (k if regime == "I" else K_REF) / D_R1
    if study == "R3A":
        return KAPPA * k / D_R1
    if study == "R3B":
        return KAPPA * k / d
    raise ValueError(study)


@lru_cache(maxsize=None)
def set_spec(name: str, d: int, t: float) -> tuple:
    """((family, mu, s) per column).  s = nan if the target needs s > S_MAX (cell then 'unmatched', see protocol)."""
    fams = set_families(name, d)
    out = [None] * d
    for fam in (_B, _P, _G):
        idx = [c for c, f in enumerate(fams) if f == fam]
        for c, m in zip(idx, rd.mu_values(fam, len(idx), "mid")):
            out[c] = (fam, float(m), rd.solve_scale(fam, float(m), t))
    return tuple(out)


def frame(ds: int, d: int, k: int) -> np.ndarray:
    rng = np.random.default_rng(np.random.SeedSequence([ds, 1, d]))
    if d >= k:
        return rd.tight_frame(rng, d, k)
    Q, _ = np.linalg.qr(rng.standard_normal((k, d)))
    return Q.T.copy()                # d x k, orthonormal (unit-norm) rows


def population_jx(spec, U) -> np.ndarray:
    k = U.shape[1]
    J = np.zeros((k, k))
    for (fam, m, s), u in zip(spec, U):
        J += rd.expected_info(fam, m, s) * np.outer(u, u)
    return J


# --------------------------------------------------------------------------------------------- data
def dataset_seed(k: int, rep: int) -> int:
    return NEW_BASE + 1000 * k + rep


@lru_cache(maxsize=32)
def latent(k: int, rep: int) -> dict:
    ds = dataset_seed(k, rep)
    rng = np.random.default_rng(np.random.SeedSequence([ds, 0]))
    Z = rng.standard_normal((N, k))
    uy = np.random.default_rng(np.random.SeedSequence([ds, 2])).random((N, N))
    return {"Z": Z, "uy": uy, "ds": ds}


@lru_cache(maxsize=64)
def y_data(k: int, rep: int, regime: str) -> dict:
    lat = latent(k, rep)
    cal = y_calibration(regime, k)
    eta = cal["w0"] + cal["w"] * (lat["Z"] @ lat["Z"].T)
    up = np.triu(np.ones((N, N), dtype=bool), 1)
    Y = np.zeros((N, N))
    Y[up] = (lat["uy"][up] < expit(eta[up])).astype(float)
    return {"Y": Y + Y.T, "w0": cal["w0"], "w": cal["w"]}


@lru_cache(maxsize=256)
def x_data(k: int, rep: int, name: str, d: int, t: float) -> dict:
    lat = latent(k, rep)
    spec = set_spec(name, d, t)
    if any(not np.isfinite(s[2]) for s in spec):
        raise ValueError(f"unmatched X set {name} d={d} t={t}")
    U = frame(lat["ds"], d, k)
    fams = [s[0] for s in spec]
    mu = np.array([s[1] for s in spec])
    F = np.array([s[2] for s in spec])[:, None] * U
    eta = mu[None, :] + lat["Z"] @ F.T
    g = np.random.default_rng(np.random.SeedSequence([lat["ds"], 3, SET_CODE[name], d]))
    uu, ee = g.random((N, d)), g.standard_normal((N, d))
    X = np.empty((N, d))
    for c, fam in enumerate(fams):
        if fam == _B:
            X[:, c] = (uu[:, c] < expit(eta[:, c])).astype(float)
        elif fam == _P:
            X[:, c] = _poisson.ppf(uu[:, c], np.exp(eta[:, c]))
        else:
            X[:, c] = eta[:, c] + SIGMA_G * ee[:, c]
    return {"X": X, "fams": fams, "mu": mu, "F": F, "U": U, "spec": spec}


# --------------------------------------------------------------------------------------------- manifests
def _seeds(k: int, rep: int, t: int) -> dict:
    ds = dataset_seed(k, rep)
    return {"data_seed": ds, "init_seed": kd.init_seed(ds, t), "mc_seed": kd.mc_seed(ds, t)}


def _arm(arm: str) -> tuple[str, str]:
    if arm == "YO":
        return "P", "yonly"
    name, how = arm.split("-")
    return name, {"COR": "correct", "FG": "gaussian"}[how]


def candidates(k: int) -> tuple[int, ...]:
    return tuple(range(max(1, k - R1B_HALF_WIDTH), k + R1B_HALF_WIDTH + 1))


def manifest(exp: str) -> list[dict]:
    rows = []
    if exp == "R1A":
        for reg, ks, arms in (("I", R1_K, R1A_ARMS_I), ("T", R1A_T_K, R1A_ARMS_T)):
            for k in ks:
                for rep in REPS:
                    for arm in arms:
                        name, how = _arm(arm)
                        for t in INITS:
                            rows.append({"exp": exp, "fit_id": f"R1A-{reg}-KT{k}-r{rep}-{arm}-t{t}", "study": "R1",
                                         "regime": reg, "k_true": k, "rep": rep, "k": k, "d": D_R1, "xset": name,
                                         "how": how, "arm": arm, "t": t, "num_iter": R1A_ITER, "clap": False,
                                         **_seeds(k, rep, t)})
    elif exp == "R1B":
        for reg, name, how, ks in R1B_CELLS:
            for k in ks:
                for rep in REPS:
                    for kk in candidates(k):
                        for t in INITS:
                            arm = f"{name}-{'COR' if how == 'correct' else 'FG'}"
                            rows.append({"exp": exp, "fit_id": f"R1B-{reg}-KT{k}-r{rep}-{arm}-k{kk:02d}-t{t}",
                                         "study": "R1", "regime": reg, "k_true": k, "rep": rep, "k": kk, "d": D_R1,
                                         "xset": name, "how": how, "arm": arm, "t": t, "num_iter": R1B_ITER,
                                         "clap": True, **_seeds(k, rep, t)})
    elif exp == "R3":
        for mode, ds_, arms in (("A", R3_D, R3_ARMS_A), ("B", R3_B_D, R3_ARMS_B)):
            for d in ds_:
                for k in R3_K:
                    for rep in REPS:
                        for arm in arms:
                            name, how = _arm(arm)
                            if mode == "A" and d == D_R1 and name in ("P", "M"):
                                continue     # identical to R1A regime I (reused, see r3_reuse_map)
                            for t in INITS:
                                rows.append({"exp": exp, "fit_id": f"R3-{mode}-d{d:02d}-KT{k}-r{rep}-{arm}-t{t}",
                                             "study": f"R3{mode}", "regime": "I", "mode": mode, "k_true": k,
                                             "rep": rep, "k": k, "d": d, "xset": name, "how": how, "arm": arm,
                                             "t": t, "num_iter": R3_ITER, "clap": False, **_seeds(k, rep, t)})
    else:
        raise ValueError(exp)
    return rows


def r3_reuse_map() -> dict:
    """R3 cells that are the same fits as R1A regime I (d = 15, P / M arms, and YO for K 3 / 7)."""
    out = {}
    for k in R3_K:
        for rep in REPS:
            for arm in ("P-COR", "P-FG", "M-COR", "M-FG", "YO"):
                for t in INITS:
                    out[f"R3-A-d15-KT{k}-r{rep}-{arm}-t{t}"] = f"R1A-I-KT{k}-r{rep}-{arm}-t{t}"
    return out


def job_target(job: dict) -> float:
    if job["study"] == "R1":
        return column_target("R1", int(job["k_true"]), int(job["d"]), job["regime"])
    return column_target(job["study"], int(job["k_true"]), int(job["d"]))


def job_data(job: dict) -> dict:
    k, rep = int(job["k_true"]), int(job["rep"])
    yd = y_data(k, rep, job["regime"])
    xd = x_data(k, rep, job["xset"], int(job["d"]), job_target(job))
    return {"Z": latent(k, rep)["Z"], "Y": yd["Y"], "w0": yd["w0"], "w": yd["w"], **xd}


def new_data_seeds() -> set[int]:
    return {dataset_seed(k, rep) for k in R1_K for rep in REPS}
