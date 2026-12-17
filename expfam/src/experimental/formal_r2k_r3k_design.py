"""FORMAL R2-K / R3-K (designed 2026-12-11, NOT executed): effect of n and d on K selection of the formal mu_x model.

Pure design functions (no inference).  Estimator = formal_model.fit_formal (unchanged).  The fits use the R1B v2
fit protocol unchanged: 40 MCEM iterations, state copies after iterations 10 and 20, C_Q and C_Lap v2 at 10 / 20 / 40,
2 inits, candidates max(1, K_TRUE - 3) .. K_TRUE + 3 (formal_r1r3_design.candidates), X = all Poisson fitted with the
correct family + mu (arm P-COR), Y = Bernoulli.  Nothing in formal_r1r3_design.py / formal_r1b_v2_design.py changes.

R2-K (n):  n in {75, 150, 300}, d = 15, K_TRUE in {3, 7, 9}, 10 datasets per cell.
    Generator = the R1 regime-I rule of formal_r1r3_design with n changed and NOTHING else:
      fixed : (w0_K, w_K) = y_calibration('I', K) (density 0.20, solved at n = 150), the X set P (d = 15, mu at the
              stratum midpoints), the per-column information t = KAPPA K / 15, the tight-frame rule, the draw rules.
      varies: per-node Y information along a latent direction I_Y(n) = w^2 (n - 1) E[A''(.) z_1^2]
              = I_Y(150) (n - 1) / 149  (x 0.497 at n = 75, x 2.007 at n = 300); the number of observations behind
              the global parameters (F, mu: n rows; w0, w: n (n - 1) / 2 pairs); the C_Q / C_Lap log n penalty.
      per-node X information J_X = KAPPA I_K does NOT depend on n.
    n = 150: the R1B v2 regime-I P-COR fits (same data, seeds, estimator, iterations, snapshots, criteria): REUSED.
    n = 75 / 300: NEW datasets (new seeds, disjoint); hence the comparison across n is between independent datasets
    (unpaired).  Z, U, Y uniforms and X uniforms are drawn exactly as formal_r1r3_design.latent / y_data / x_data with
    n rows (bit identity with formal_r1r3_design at n = 150 is tested).
R3-K (d):  n = 150, d in {5, 15, 60}, K_TRUE in {3, 7, 9}, modes A (per-column information fixed, t = KAPPA K / 15)
    and B (total X information fixed, t = KAPPA K / d), exactly the R3 generator (formal_r1r3_design.x_data with the
    R3 datasets: same Z, Y; X drawn per d).  d = 15: modes A and B coincide with R1B v2 regime I P-COR: REUSED.
    Comparisons across d and between modes are PAIRED (same Z and Y, same latent directions source).
    d = 5 < K_TRUE (K_TRUE 7, 9) is rank deficient (rank F = 5): tabulated separately.
    R3 fits (K = K_TRUE, 40 iterations) have no C_Lap and no 10 / 20 states: they are NOT reused for selection; the
    160 R3 P-COR fits at d 5 / 60, K_TRUE 3 / 7 are the same jobs as the K = K_TRUE fits here and serve as a
    reproducibility check (r3_twin_map).
Fits: 2 new n x 400 + 4 new (mode, d) x 400 = 2,400 new; 400 R1B v2 fits reused.
"""
from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.special import expit
from scipy.stats import poisson as _poisson

_HERE = Path(__file__).parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import formal_r1r3_design as r3d  # noqa: E402
import k_exp2_design as kd  # noqa: E402

DESIGN_VERSION = "formal-r2k-r3k-v1"
NEW_BASE = 90_261_211_000
N_BASE = 150
N_LIST = (75, 150, 300)
NEW_N = (75, 300)
K_LIST = (3, 7, 9)
D_LIST = (5, 15, 60)
NEW_D = (5, 60)
MODES = ("A", "B")
D_BASE = r3d.D_R1
REPS = r3d.REPS
INITS = r3d.INITS
ITER = 40
SNAPSHOTS = (10, 20)
STATES = (10, 20, 40)
PRIMARY = 40
CAP = 2400
PILOT_CAP = 12
ARM = "P-COR"
XSET = "P"


# --------------------------------------------------------------------------------------------- seeds / data
def dataset_seed(n: int, k: int, rep: int) -> int:
    if n == N_BASE:
        return r3d.dataset_seed(k, rep)
    return NEW_BASE + 10_000 * NEW_N.index(n) + 1_000 * k + rep


def gen(ds: int, n: int, k: int, d: int, t: float) -> dict:
    """formal_r1r3_design.latent / y_data('I') / x_data('P') with n rows (same seed streams and rules)."""
    rng = np.random.default_rng(np.random.SeedSequence([ds, 0]))
    Z = rng.standard_normal((n, k))
    uy = np.random.default_rng(np.random.SeedSequence([ds, 2])).random((n, n))
    cal = r3d.y_calibration("I", k)
    eta = cal["w0"] + cal["w"] * (Z @ Z.T)
    up = np.triu(np.ones((n, n), dtype=bool), 1)
    Y = np.zeros((n, n))
    Y[up] = (uy[up] < expit(eta[up])).astype(float)
    Y = Y + Y.T
    spec = r3d.set_spec(XSET, d, t)
    if any(not np.isfinite(s[2]) for s in spec):
        raise ValueError(f"unmatched X set d={d} t={t}")
    U = r3d.frame(ds, d, k)
    fams = [s[0] for s in spec]
    mu = np.array([s[1] for s in spec])
    F = np.array([s[2] for s in spec])[:, None] * U
    etax = mu[None, :] + Z @ F.T
    g = np.random.default_rng(np.random.SeedSequence([ds, 3, r3d.SET_CODE[XSET], d]))
    uu, _ = g.random((n, d)), g.standard_normal((n, d))
    X = _poisson.ppf(uu, np.exp(etax))
    return {"Z": Z, "Y": Y, "w0": cal["w0"], "w": cal["w"], "X": X, "fams": fams, "mu": mu, "F": F, "U": U,
            "spec": spec}


def col_target(job: dict) -> float:
    """By mode, not by exp: the runner hands fit_one a copy with exp = 'R1B' (R1B v2 fit path)."""
    if job["mode"] == "":            # R2-K
        if int(job["d"]) != D_BASE:
            raise ValueError("R2-K job with d != 15")
        return r3d.column_target("R1", int(job["k_true"]), D_BASE, "I")
    return r3d.column_target("R3" + job["mode"], int(job["k_true"]), int(job["d"]))


@lru_cache(maxsize=64)
def _data(n: int, k: int, rep: int, d: int, t: float) -> dict:
    return gen(dataset_seed(n, k, rep), n, k, d, t)


def job_data(job: dict) -> dict:
    n, k, rep, d = int(job["n"]), int(job["k_true"]), int(job["rep"]), int(job["d"])
    return _data(n, k, rep, d, col_target(job))


def pkey(job: dict) -> str:
    return f"{job['exp']}|{job['mode']}|{job['n']}|{job['k_true']}|{job['rep']}|{job['d']}|{col_target(job)!r}"


# --------------------------------------------------------------------------------------------- manifests
def _job(exp, mode, n, d, k_true, rep, k, t) -> dict:
    ds = dataset_seed(n, k_true, rep)
    cond = f"n{n:03d}" if exp == "R2K" else f"{mode}-d{d:02d}"
    return {"exp": exp, "fit_id": f"{exp}-{cond}-KT{k_true}-r{rep}-k{k:02d}-t{t}", "mode": mode, "n": n, "d": d,
            "regime": "I", "k_true": k_true, "rep": rep, "k": k, "xset": XSET, "how": "correct", "arm": ARM, "t": t,
            "num_iter": ITER, "clap": True, "data_seed": ds, "init_seed": kd.init_seed(ds, t),
            "mc_seed": kd.mc_seed(ds, t)}


def conditions() -> list[tuple]:
    """(exp, mode, n, d) of every cell including the reused baseline (n = 150, d = 15)."""
    return ([("R2K", "", n, D_BASE) for n in N_LIST]
            + [("R3K", m, N_BASE, d) for m in MODES for d in D_LIST])


def manifest() -> list[dict]:
    """NEW fits only (the baseline cells are read from R1B v2, see reuse_map)."""
    rows = []
    for exp, mode, n, d in conditions():
        if n == N_BASE and d == D_BASE:
            continue
        for kt in K_LIST:
            for rep in REPS:
                for k in r3d.candidates(kt):
                    for t in INITS:
                        rows.append(_job(exp, mode, n, d, kt, rep, k, t))
    return rows


def baseline_jobs() -> list[dict]:
    """Virtual jobs of the reused baseline cells (R2K n150 and R3K A/B d15) - read, never run."""
    return [_job(exp, mode, n, d, kt, rep, k, t) for exp, mode, n, d in conditions() if n == N_BASE and d == D_BASE
            for kt in K_LIST for rep in REPS for k in r3d.candidates(kt) for t in INITS]


def reuse_map() -> dict:
    """virtual baseline fit_id -> R1B v2 fit_id (same data, seeds, estimator, 40 iterations, states 10 / 20, C_Lap)."""
    return {j["fit_id"]: f"R1B2-I-KT{j['k_true']}-r{j['rep']}-{ARM}-k{j['k']:02d}-t{j['t']}" for j in baseline_jobs()}


def r3_twin_map() -> dict:
    """new fit_id -> R3 fit_id for the K = K_TRUE fits that R3 already ran (reproducibility check only)."""
    out = {}
    for j in manifest():
        if j["exp"] == "R3K" and j["k"] == j["k_true"] and j["k_true"] in r3d.R3_K:
            out[j["fit_id"]] = f"R3-{j['mode']}-d{j['d']:02d}-KT{j['k_true']}-r{j['rep']}-{ARM}-t{j['t']}"
    return out


def new_data_seeds() -> set[int]:
    return {dataset_seed(n, k, r) for n in NEW_N for k in K_LIST for r in REPS}


def rank_deficient(d: int, k_true: int) -> bool:
    return d < k_true
