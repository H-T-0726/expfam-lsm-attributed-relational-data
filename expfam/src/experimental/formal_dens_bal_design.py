"""FORMAL DENS / BAL (designed 2026-12-12, NOT executed): Y edge density and the X-Y information balance for the formal
mu_x model.  Pure design functions (no inference).  Estimator = formal_model.fit_formal through
run_formal_r1r3.fit_one (unchanged), lineage E intercept, L = 10, 2 inits, 40 MCEM iterations.

Data (researcher decision D1 = plan S, 2026-12-12): the R1 datasets are shared ON PURPOSE.  Every dataset is
(K_TRUE, rep) of formal_r1r3_design: the same z_i, the same Y uniform matrix u and the same X uniforms
(formal_r1r3_design.latent / x_data), the same data seed and the same init / MC seeds.  No new data seed exists.
This experiment is therefore NOT a replication independent of R1: it is a paired extension on the R1 datasets.
  Y  : y_ij = 1[u_ij < sigmoid(w0 + w z_i^T z_j)]  (formal_r1r3_design.y_data with (w0, w) of the Y condition)
  X  : formal_r1r3_design.x_data(K, rep, set, 15, t = lambda_x K / 15)  (P = all Poisson, M = cyclic B, P, G)
  At (density 0.2, w = w_K, lambda_x 2) the data are bit identical to R1 regime I (tested; reuse of R1A / R1B v2).
Y conditions (n = 150, population quantities, formal_r1r3_design._y_moments / y_info):
  D002 D005 D010 D020 D050 : w = w_K (y_calibration('I', K)), w0 solves density 0.02 / 0.05 / 0.10 / 0.20 / 0.50
                              (D020 = R1 exactly).  With w fixed, p_ij is increasing in w0 -> nested graphs.
  M005 M050                : per-direction I_Y = 8, density 0.05 / 0.50 (w and w0 solved jointly)
  Y2  Y8                   : per-direction I_Y = 2 / 8 at density 0.20 (Y8 is also the DENS-M density-0.2 point)
Cells (recommended plan, researcher decision 2026-12-12):
  Z (K = K_TRUE, no snapshots, no C_Lap): DENS D002 D005 D010 D050 x {P-COR, P-FG, M-COR, M-FG, YO};
     DENS-M M005 M050 x {P-COR, P-FG, YO}; BAL lambda_x {0.5, 2, 8} x {Y2, Y8, D020} except (2, D020) x {P-COR, P-FG},
     YO at Y2 / Y8 (YO ignores X; X = P set at lambda 2 as R1A).
  K (candidates max(1, K_TRUE - 3) .. K_TRUE + 3, R1B v2 fit path: states 10 / 20 / 40, C_Q and C_Lap v2):
     P-COR at (2, D002), (2, D005), (8, Y2), (2, Y8), (0.5, D020).
  K_TRUE 3, 7, 9; 10 datasets (reps 0..9); inits 0, 1.
  The Z cells of P-COR that are also K cells are NOT run twice: the K fit with k = K_TRUE is the Z fit (zk_map).  The
  R1B v2 fit path (snapshots, C_Lap after the fit) leaves the trajectory unchanged: R1A vs R1B v2 at k = K_TRUE are
  bit identical in 420 / 420 pairs (rmse, Q, C_Q, w0, w and every NPZ array; checked 2026-12-12) and test_ tested.
  Reused: R1A (Z, D020 lambda 2, 5 arms) and R1B v2 (K, P-COR, D020 lambda 2).
YO K selection is NOT run: C_Q and C_Lap v2 count the X loadings (K d - K(K-1)/2) that YO fixes at 0.
"""
from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit

_HERE = Path(__file__).parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import formal_r1r3_design as r3d  # noqa: E402
import k_exp2_design as kd  # noqa: E402

DESIGN_VERSION = "formal-dens-bal-v1"
N = r3d.N
D = r3d.D_R1
K_LIST = (3, 7, 9)
REPS = r3d.REPS
INITS = r3d.INITS
ITER = 40
SNAPSHOTS = (10, 20)
STATES = (10, 20, 40)
PRIMARY = 40
PILOT_REP = 100
PILOT_CAP = 16
IY_MID = 8.0
Y_CONDS = {  # name: (kind, level, density); kind 'wK' = w fixed at w_K, 'iy' = per-direction I_Y fixed at level
    "D002": ("wK", None, 0.02), "D005": ("wK", None, 0.05), "D010": ("wK", None, 0.10),
    "D020": ("wK", None, 0.20), "D050": ("wK", None, 0.50),
    "M005": ("iy", IY_MID, 0.05), "M050": ("iy", IY_MID, 0.50),
    "Y2": ("iy", 2.0, 0.20), "Y8": ("iy", IY_MID, 0.20)}
BASE = ("D020", 2.0)
ARMS = {"P-COR": ("P", "correct"), "P-FG": ("P", "gaussian"), "M-COR": ("M", "correct"),
        "M-FG": ("M", "gaussian"), "YO": ("P", "yonly")}
Z_CELLS = ([("DENS", y, 2.0, a) for y in ("D002", "D005", "D010", "D050") for a in ARMS]
           + [("DENS-M", y, 2.0, a) for y in ("M005", "M050") for a in ("P-COR", "P-FG", "YO")]
           + [("BAL", y, lam, a) for lam in (0.5, 2.0, 8.0) for y in ("Y2", "Y8", "D020")
              if (y, lam) != BASE for a in ("P-COR", "P-FG")]
           + [("BAL", y, 2.0, "YO") for y in ("Y2", "Y8")])
K_CELLS = [("DENS", "D002", 2.0, "P-COR"), ("DENS", "D005", 2.0, "P-COR"), ("BAL", "Y2", 8.0, "P-COR"),
           ("BAL", "Y8", 2.0, "P-COR"), ("BAL", "D020", 0.5, "P-COR")]
BASE_Z = [("BASE", "D020", 2.0, a) for a in ARMS]
BASE_K = [("BASE", "D020", 2.0, "P-COR")]


# --------------------------------------------------------------------------------------------- Y calibration
def _w0_for(k: int, w: float, dens: float) -> float:
    return float(brentq(lambda a: r3d._y_moments(k, a, w)[0] - dens, -60.0, 20.0, xtol=1e-14, rtol=1e-14))


def _iy(k: int, w: float, dens: float) -> float:
    return r3d.y_info(k, _w0_for(k, w, dens), w)


@lru_cache(maxsize=None)
def y_cal(k: int, ycond: str) -> dict:
    """(w0, w) of a Y condition, checked by the independent quadrature (formal_r1r3_design._y_moments_grid)."""
    kind, level, dens = Y_CONDS[ycond]
    if ycond == "D020":
        c = r3d.y_calibration("I", k)
        w0, w = c["w0"], c["w"]
    elif kind == "wK":
        w = r3d.y_calibration("I", k)["w"]
        w0 = _w0_for(k, w, dens)
    else:
        if _iy(k, 8.0, dens) < level:
            raise RuntimeError(f"I_Y {level} not reachable at density {dens} (K {k})")
        w = float(brentq(lambda x: _iy(k, x, dens) - level, 0.01, 8.0, xtol=1e-13, rtol=1e-13))
        w0 = _w0_for(k, w, dens)
    d1, i1 = r3d._y_moments(k, w0, w)
    d2, i2 = r3d._y_moments_grid(k, w0, w)
    iy = w * w * (N - 1) * i1
    # the trapezoid grid is a coarse independent check: its relative discretisation error in the information reaches
    # ~1.1e-5 at density 0.5 / K 9, hence 1e-4 (formal_r1r3_design used 1e-5 for density 0.2 only)
    if abs(d1 - d2) > 1e-6 or abs(i1 - i2) > 1e-4 * abs(i1) or abs(d1 - dens) > 1e-8:
        raise RuntimeError(f"Y calibration check failed {ycond} K {k}: {d1} {d2} {i1} {i2}")
    if kind == "iy" and abs(iy - level) > 1e-6 * level:
        raise RuntimeError(f"I_Y check failed {ycond} K {k}: {iy}")
    return {"w0": float(w0), "w": float(w), "density": float(d1), "density_grid": float(d2), "iy": float(iy),
            "iy_grid": float(w * w * (N - 1) * i2)}


# --------------------------------------------------------------------------------------------- data
def col_target(lam: float, k: int) -> float:
    return lam * k / D            # lambda 2 -> 2.0 * k / 15 == formal_r1r3_design.column_target('R1', k, 15, 'I')


@lru_cache(maxsize=128)
def y_data(k: int, rep: int, ycond: str) -> dict:
    lat = r3d.latent(k, rep)
    cal = y_cal(k, ycond)
    eta = cal["w0"] + cal["w"] * (lat["Z"] @ lat["Z"].T)
    up = np.triu(np.ones((N, N), dtype=bool), 1)
    Y = np.zeros((N, N))
    Y[up] = (lat["uy"][up] < expit(eta[up])).astype(float)
    return {"Y": Y + Y.T, "w0": cal["w0"], "w": cal["w"]}


def data(k: int, rep: int, ycond: str, xset: str, lam: float) -> dict:
    y = y_data(k, rep, ycond)
    x = r3d.x_data(k, rep, xset, D, col_target(lam, k))
    return {"Z": r3d.latent(k, rep)["Z"], **y, **x}


def job_data(job: dict) -> dict:
    """Called inside fit_one (the runner sets formal_r1r3_design.job_data = this function in each worker)."""
    return data(int(job["k_true"]), int(job["rep"]), job["ycond"], job["xset"], float(job["lam"]))


def pkey(job: dict) -> str:
    return f"{job['k_true']}|{job['rep']}|{job['ycond']}|{job['xset']}|{float(job['lam'])!r}"


# --------------------------------------------------------------------------------------------- jobs
def cell_name(ycond: str, lam: float) -> str:
    return f"{ycond}-X{lam:g}"


def _job(kind: str, block: str, ycond: str, lam: float, arm: str, k_true: int, rep: int, k: int, t: int) -> dict:
    xset, how = ARMS[arm]
    ds = r3d.dataset_seed(k_true, rep)
    cell = cell_name(ycond, lam)
    fid = f"DB{kind}-{cell}-{arm}-KT{k_true}-r{rep}" + (f"-k{k:02d}" if kind == "K" else "") + f"-t{t}"
    return {"exp": "DB" + kind, "kind": kind, "fit_id": fid, "block": block, "cell": cell, "ycond": ycond,
            "lam": float(lam), "density_target": Y_CONDS[ycond][2], "study": "R1", "regime": "I", "mode": "",
            "n": N, "d": D, "k_true": k_true, "rep": rep, "k": k, "xset": xset, "how": how, "arm": arm, "t": t,
            "num_iter": ITER, "clap": kind == "K", "data_seed": ds, "init_seed": kd.init_seed(ds, t),
            "mc_seed": kd.mc_seed(ds, t)}


def _k_cell_keys() -> set:
    return {(y, lam, a) for _, y, lam, a in K_CELLS}


def manifest() -> list[dict]:
    """NEW fits: K fits of K_CELLS, and Z fits of Z_CELLS that are not already a K fit with k = K_TRUE."""
    rows = []
    for b, y, lam, a in K_CELLS:
        for kt in K_LIST:
            for rep in REPS:
                for k in r3d.candidates(kt):
                    for t in INITS:
                        rows.append(_job("K", b, y, lam, a, kt, rep, k, t))
    kk = _k_cell_keys()
    for b, y, lam, a in Z_CELLS:
        if (y, lam, a) in kk:
            continue
        for kt in K_LIST:
            for rep in REPS:
                for t in INITS:
                    rows.append(_job("Z", b, y, lam, a, kt, rep, kt, t))
    return rows


def virtual_z_jobs() -> list[dict]:
    """Every Z observation of the analysis (new, from a K fit, or reused from R1A), as Z jobs."""
    return [_job("Z", b, y, lam, a, kt, rep, kt, t) for b, y, lam, a in Z_CELLS + BASE_Z
            for kt in K_LIST for rep in REPS for t in INITS]


def zk_map() -> dict:
    """Z fit_id -> K fit_id with k = K_TRUE (same data, seeds, estimator, 40 iterations; not run twice)."""
    kk = _k_cell_keys()
    return {j["fit_id"]: _job("K", j["block"], j["ycond"], j["lam"], j["arm"], j["k_true"], j["rep"], j["k_true"],
                              j["t"])["fit_id"]
            for j in virtual_z_jobs() if (j["ycond"], j["lam"], j["arm"]) in kk}


def r1a_map() -> dict:
    """Z fit_id of the baseline cell -> R1A fit_id (regime I, same data / seeds / estimator / 40 iterations)."""
    return {j["fit_id"]: f"R1A-I-KT{j['k_true']}-r{j['rep']}-{j['arm']}-t{j['t']}"
            for j in virtual_z_jobs() if j["block"] == "BASE"}


def base_k_jobs() -> list[dict]:
    return [_job("K", "BASE", "D020", 2.0, "P-COR", kt, rep, k, t) for kt in K_LIST for rep in REPS
            for k in r3d.candidates(kt) for t in INITS]


def r1b2_map() -> dict:
    """K fit_id of the baseline cell -> R1B v2 fit_id (regime I, P-COR, states 10 / 20 / 40, C_Lap)."""
    return {j["fit_id"]: f"R1B2-I-KT{j['k_true']}-r{j['rep']}-P-COR-k{j['k']:02d}-t{j['t']}" for j in base_k_jobs()}


def data_keys() -> list[tuple]:
    """(k_true, rep, ycond, xset, lam) of every dataset used (new, shared and reused)."""
    keys = {(j["k_true"], j["rep"], j["ycond"], j["xset"], j["lam"])
            for j in manifest() + virtual_z_jobs() + base_k_jobs()}
    return sorted(keys)


def new_data_seeds() -> set[int]:
    return set()                  # plan S: no new data seed (R1 datasets shared on purpose)
