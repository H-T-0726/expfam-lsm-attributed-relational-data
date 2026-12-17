"""FORMAL-ROBUST (2026-12-07): robustness checks of the formal mu_x model, three pre-registered experiments.

Estimator: the frozen formal estimator (formal_model.fit_formal; lineage-E intercept estimator, Adam M-step,
scale_Z, consistent numerics, fail_fast, L = 10).  Nothing here changes a computation.

B2  Fair mixed-attribute comparison.  n = 150, K_TRUE in {3, 7}, 10 new datasets per K, Y Bernoulli (w = 1,
    w0 calibrated to edge density 0.20 as B1), true mu != 0, 10 X columns in every arm, 40 iterations, 2 inits.
    Every dataset has ONE latent Z, ONE Y and ONE set of 10 unit loading directions u_1..u_10 (an equal-norm
    tight frame: U^T U = (10 / K) I).  Five X sets are drawn from that Z as SEPARATE observation draws conditional
    on the common Z (they are not the same columns re-labelled):
        B10 / P10 / G10   10 columns of one family;
        MA                mixed, rule A: families B B B B P P P G G G, mu at within-family stratum midpoints;
        MB                mixed, rule B: families B P G B P G B P G P, mu at within-family equally spaced points
                          that include both ends of the family's mu range.
    Column c of every X set uses the direction u_c and a row scale s_c solved (before any data are drawn) so that
    its expected information E_z[A_c''(mu_c + s_c u_c^T z)] s_c^2 / phi_c equals T_K = KAPPA * K / 10.
    Hence the expected attribute information matrix J_X = sum_c E_z[A_c''] f_c f_c^T / phi_c = KAPPA I_K is the
    same for every X set (trace, eigenvalues and spread identical by construction).  Matching rule fixed before
    data: |trace(J_X) / (KAPPA K) - 1| <= 1e-6 and every s_c <= S_MAX; an X set violating it is reported as not
    matched and its contrasts are exploratory.
    Arms (8): MA-COR, MA-FG, MB-COR, MB-FG, P10, G10, B10 (correct family + mu), YO (Y only).  FG = all columns
    fitted as Gaussian + mu.  2 * 10 * 8 * 2 = 320 fits.
C2R K-selection iteration sensitivity on frozen C2 data (K-exp2 regime a, true mu = 0): series A (P-X / B-Y) and C
    (B-X / G-Y), K_TRUE 3 / 7, the first two datasets by data-seed id (rep 0, 1; the choice uses no fit result).
    Arms: COR+mu, W+mu (A: Gaussian X, C: Poisson X), COR no-mu, W no-mu.  K in {K_TRUE - 1 .. K_TRUE + 2},
    2 inits (same init / MC seeds as C2), 80 iterations, states recorded after iterations 10, 40 and 80.
    8 * 4 * 4 * 2 = 256 fits.  Post-hoc diagnostic (labelled as such): the one C2 formal over-selection,
    C2-A-a-KT7-r7 with A-W1 (Gaussian X + mu), K 6..9, 2 inits, same 80-iteration protocol: 8 fits.
NS  n sensitivity.  n in {75, 300}, K_TRUE in {3, 7}, 8 datasets per cell, the B2 generator (same w, w0, mu, KAPPA,
    tight frame) with n changed; each dataset carries Z, Y and two X sets (P10 and MA).  Arms: P10-COR, P10-FG,
    MA-COR, MA-FG, YO (YO ignores X, so one YO arm serves both X designs).  40 iterations, 2 inits.
    2 * 2 * 8 * 5 * 2 = 320 fits.  Y information per node grows with n (w, w0 fixed: the generating distribution
    of a pair is the same in every cell); the X / Y information ratio is reported.
"""
from __future__ import annotations

import math
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit

_HERE = Path(__file__).parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import fair_x_design as fd  # noqa: E402
import k_exp2_design as kd  # noqa: E402
import mu_x_design as mx  # noqa: E402
from data_generator_canonical import (  # noqa: E402
    DEFAULT_POISSON_LAMBDA_MAX,
    canonical_poisson_rate,
    canonical_sigmoid,
)

DESIGN_VERSION = "formal-robust-v1"
ROOT = _HERE.parents[2]
NEW_BASE = 70_261_207_000            # disjoint from every data / init / MC seed stored under expfam/results
INITS = (0, 1)
D_X = 10
SIGMA_G = 1.0
W_Y = 1.0
KAPPA = 2.0                          # per-latent-dimension expected X information (fixed before data, see protocol)
S_MAX = 8.0
MATCH_TOL = 1e-6
FAM_RANGE = {"bernoulli": mx.MU_GRID["bernoulli"], "poisson": mx.MU_GRID["poisson"], "gaussian": (-1.0, 3.0)}
ITER = {"B2": 40, "NS": 40, "C2R": 80}
SNAPSHOTS = (10, 40, 80)
CAPS = {"B2": 320, "C2R": 256, "NS": 384, "PILOT": 24, "DIAG": 16, "TOTAL": 1000}
PLANNED = {"B2": 320, "C2R": 256, "NS": 320, "DIAG": 8}
TIE_TOL = 1e-9
_B, _P, _G = "bernoulli", "poisson", "gaussian"
XSET_FAMS = {"B10": [_B] * 10, "P10": [_P] * 10, "G10": [_G] * 10,
             "MA": [_B] * 4 + [_P] * 3 + [_G] * 3,
             "MB": [_B, _P, _G, _B, _P, _G, _B, _P, _G, _P]}
XSET_RULE = {"B10": "mid", "P10": "mid", "G10": "mid", "MA": "mid", "MB": "ends"}
XSET_INDEX = {"B10": 1, "P10": 2, "G10": 3, "MA": 4, "MB": 5}
B2_ARMS = {"MA-COR": ("MA", "correct"), "MA-FG": ("MA", "gaussian"), "MB-COR": ("MB", "correct"),
           "MB-FG": ("MB", "gaussian"), "P10": ("P10", "correct"), "G10": ("G10", "correct"),
           "B10": ("B10", "correct"), "YO": ("G10", "yonly")}
NS_ARMS = {"P10-COR": ("P10", "correct"), "P10-FG": ("P10", "gaussian"), "MA-COR": ("MA", "correct"),
           "MA-FG": ("MA", "gaussian"), "YO": ("P10", "yonly")}
NS_N = (75, 300)
NS_REPS = 8
C2R_SERIES = {"A": {"COR": "poisson", "W": "gaussian"}, "C": {"COR": "bernoulli", "W": "poisson"}}
C2R_ARMS = ("COR-MU", "W-MU", "COR-M0", "W-M0")
C2R_REPS = (0, 1)
DIAG_CASE = {"series": "A", "k_true": 7, "rep": 7, "arm": "W-MU", "ks": (6, 7, 8, 9)}


# --------------------------------------------------------------------------------------------- information
_XI = np.linspace(-10.0, 10.0, 40001)
_PDF = np.exp(-_XI ** 2 / 2) / math.sqrt(2 * math.pi)
_DXI = _XI[1] - _XI[0]


def a2(fam: str, eta: np.ndarray) -> np.ndarray:
    """A''(eta) of the canonical family (variance function)."""
    if fam == _B:
        p = expit(eta)
        return p * (1.0 - p)
    if fam == _P:
        return np.exp(eta)
    return np.ones_like(eta)


def phi(fam: str) -> float:
    return SIGMA_G ** 2 if fam == _G else 1.0


def expected_info(fam: str, mu: float, s: float) -> float:
    """E_z[A''(mu + s u^T z)] s^2 / phi for ||u|| = 1, z ~ N(0, I): a 1-D Gaussian integral (fine grid)."""
    return float(np.sum(a2(fam, mu + s * _XI) * _PDF) * _DXI * s * s / phi(fam))


def target_info(k: int) -> float:
    return KAPPA * k / D_X


def solve_scale(fam: str, mu: float, target: float) -> float:
    """Row scale s with expected_info = target (rule fixed before data).  nan if s > S_MAX would be needed."""
    f = lambda s: expected_info(fam, mu, s) - target  # noqa: E731
    if f(S_MAX) < 0:
        return float("nan")
    return float(brentq(f, 1e-6, S_MAX, xtol=1e-14, rtol=1e-14, maxiter=500))


def mu_values(fam: str, n_f: int, rule: str) -> np.ndarray:
    lo, hi = FAM_RANGE[fam]
    if rule == "mid":
        return lo + (hi - lo) * (np.arange(n_f) + 0.5) / n_f
    return np.linspace(lo, hi, n_f) if n_f > 1 else np.array([(lo + hi) / 2])


@lru_cache(maxsize=None)
def xset_spec(name: str, k: int) -> tuple:
    """((family, mu, s) for c = 0..9) of an X set.  Depends on K only through the target information."""
    fams = XSET_FAMS[name]
    out = [None] * D_X
    for fam in (_B, _P, _G):
        idx = [c for c, f in enumerate(fams) if f == fam]
        for c, m in zip(idx, mu_values(fam, len(idx), XSET_RULE[name])):
            out[c] = (fam, float(m), solve_scale(fam, float(m), target_info(k)))
    return tuple(out)


def tight_frame(rng: np.random.Generator, d: int, k: int, n_iter: int = 2000) -> np.ndarray:
    """Equal-norm (unit rows) tight frame U (d x k), U^T U ~= (d / k) I, by alternating projections."""
    U = rng.standard_normal((d, k))
    for _ in range(n_iter):
        U /= np.linalg.norm(U, axis=1, keepdims=True)
        w, V = np.linalg.eigh(U.T @ U)
        U = math.sqrt(d / k) * U @ (V @ np.diag(w ** -0.5) @ V.T)
    U /= np.linalg.norm(U, axis=1, keepdims=True)
    return U


def loadings(name: str, k: int, U: np.ndarray) -> tuple[list[str], np.ndarray, np.ndarray]:
    spec = xset_spec(name, k)
    fams = [s[0] for s in spec]
    mu = np.array([s[1] for s in spec])
    F = np.array([s[2] for s in spec])[:, None] * U
    return fams, mu, F


def population_jx(fams, mu, F) -> np.ndarray:
    J = np.zeros((F.shape[1], F.shape[1]))
    for c, fam in enumerate(fams):
        s = float(np.linalg.norm(F[c]))
        J += expected_info(fam, float(mu[c]), s) / (s * s) * np.outer(F[c], F[c])
    return J


def sample_jx(fams, mu, F, Z) -> np.ndarray:
    J = np.zeros((F.shape[1], F.shape[1]))
    for c, fam in enumerate(fams):
        J += float(np.mean(a2(fam, mu[c] + Z @ F[c]))) / phi(fam) * np.outer(F[c], F[c])
    return J


def predicted_rmse(Z, fams, mu, F, w0: float, w: float, family_y: str = _B, phi_y: float = 1.0,
                   use_x: bool = True) -> dict:
    """Per-node posterior precision at the TRUE parameters (descriptive, Laplace / Cramer-Rao type):
    J_i = I + sum_c A_c''(eta_ic) / phi_c f_c f_c^T + w^2 sum_{j != i} A_Y''(eta_ij) / phi_Y z_j z_j^T;
    predicted RMSE = sqrt(mean_i tr(J_i^{-1}) / K).  Also returns the mean X and Y parts of tr(J_i)."""
    n, k = Z.shape
    JX = np.zeros((n, k, k))
    if use_x:
        for c, fam in enumerate(fams):
            a = a2(fam, mu[c] + Z @ F[c]) / phi(fam)
            JX += a[:, None, None] * np.outer(F[c], F[c])[None]
    A = a2(family_y, w0 + w * Z @ Z.T) / phi_y
    np.fill_diagonal(A, 0.0)
    JY = w ** 2 * np.einsum("ij,ja,jb->iab", A, Z, Z)
    J = np.eye(k)[None] + JX + JY
    tr = np.array([np.trace(np.linalg.inv(J[i])) for i in range(n)])
    trx = np.einsum("iaa->i", JX)
    return {"pred_rmse": float(np.sqrt(tr.mean() / k)), "x_trace_node_mean": float(trx.mean()),
            "x_trace_node_cv": float(trx.std() / trx.mean()) if trx.mean() > 0 else float("nan"),
            "y_trace_node_mean": float(np.einsum("iaa->i", JY).mean())}


# --------------------------------------------------------------------------------------------- data
def dataset_seed(exp: str, kt: int, rep: int, n: int = 150) -> int:
    if exp == "B2":
        return NEW_BASE + 1_000 * kt + rep
    if exp == "NS":
        return NEW_BASE + 100_000 + 10_000 * NS_N.index(n) + 1_000 * kt + rep
    raise ValueError(exp)


def draw_x(seed: int, name: str, Z: np.ndarray, fams, mu, F) -> np.ndarray:
    rng = np.random.default_rng(np.random.SeedSequence([seed, XSET_INDEX[name]]))
    eta = mu[None, :] + Z @ F.T
    X = np.empty_like(eta)
    for c, fam in enumerate(fams):
        if fam == _B:
            X[:, c] = rng.binomial(1, canonical_sigmoid(eta[:, c]))
        elif fam == _P:
            X[:, c] = rng.poisson(canonical_poisson_rate(eta[:, c], lambda_max=DEFAULT_POISSON_LAMBDA_MAX))
        else:
            X[:, c] = eta[:, c] + SIGMA_G * rng.standard_normal(eta.shape[0])
    return X.astype(float)


@lru_cache(maxsize=64)
def gen(exp: str, kt: int, rep: int, n: int = 150) -> dict:
    """Z, U, Y and every X set of one dataset (X sets drawn separately, conditional on the common Z)."""
    ds = dataset_seed(exp, kt, rep, n)
    rng = np.random.default_rng(ds)
    Z = rng.standard_normal((n, kt))
    U = tight_frame(rng, D_X, kt)
    w0 = float(fd.calibration(kt)["w0"])
    up = np.triu(np.ones((n, n), dtype=bool), 1)
    Y = np.zeros((n, n))
    Y[up] = rng.binomial(1, canonical_sigmoid((w0 + W_Y * (Z @ Z.T))[up])).astype(float)
    Y = Y + Y.T
    names = ("B10", "P10", "G10", "MA", "MB") if exp == "B2" else ("P10", "MA")
    xs = {}
    for name in names:
        fams, mu, F = loadings(name, kt, U)
        xs[name] = {"fams": fams, "mu": mu, "F": F, "X": draw_x(ds, name, Z, fams, mu, F)}
    return {"Z": Z, "U": U, "Y": Y, "w0": w0, "w": W_Y, "data_seed": ds, "n": n, "xsets": xs}


def c2_data(series: str, kt: int, rep: int) -> dict:
    spec = kd.dataset_spec(series, "a", kt, rep, kd.bernoulli_w0_table())
    g = kd.generate(spec)
    b = g.as_dict() if hasattr(g, "as_dict") else dict(g)
    return {"Z": b["Z"], "F": b["F"], "X": b["X"], "Y": b["Y"], "data_seed": spec.seed,
            "family_x": kd.SERIES[series][0], "family_y": kd.SERIES[series][1]}


# --------------------------------------------------------------------------------------------- manifests
def _seeds(ds: int, t: int) -> dict:
    return {"init_seed": kd.init_seed(ds, t), "mc_seed": kd.mc_seed(ds, t)}


def manifest(exp: str) -> list[dict]:
    out = []
    if exp == "B2":
        for kt in (3, 7):
            for rep in range(10):
                ds = dataset_seed("B2", kt, rep)
                did = f"B2-KT{kt}-r{rep}"
                for arm, (xset, how) in B2_ARMS.items():
                    for t in INITS:
                        out.append({"fit_id": f"{did}-{arm}-t{t}", "exp": "B2", "dataset_id": did, "n": 150,
                                    "k_true": kt, "rep": rep, "k": kt, "arm": arm, "xset": xset, "how": how,
                                    "series": "B2", "family_y": _B, "num_iter": ITER["B2"], "t": t,
                                    "data_seed": ds, **_seeds(ds, t)})
    elif exp == "NS":
        for n in NS_N:
            for kt in (3, 7):
                for rep in range(NS_REPS):
                    ds = dataset_seed("NS", kt, rep, n)
                    did = f"NS-n{n}-KT{kt}-r{rep}"
                    for arm, (xset, how) in NS_ARMS.items():
                        for t in INITS:
                            out.append({"fit_id": f"{did}-{arm}-t{t}", "exp": "NS", "dataset_id": did, "n": n,
                                        "k_true": kt, "rep": rep, "k": kt, "arm": arm, "xset": xset, "how": how,
                                        "series": "NS", "family_y": _B, "num_iter": ITER["NS"], "t": t,
                                        "data_seed": ds, **_seeds(ds, t)})
    elif exp in ("C2R", "DIAG"):
        cases = []
        if exp == "C2R":
            for s in C2R_SERIES:
                for kt in (3, 7):
                    for rep in C2R_REPS:
                        for arm in C2R_ARMS:
                            for k in range(kt - 1, kt + 3):
                                cases.append((s, kt, rep, arm, k))
        else:
            c = DIAG_CASE
            cases = [(c["series"], c["k_true"], c["rep"], c["arm"], k) for k in c["ks"]]
        for s, kt, rep, arm, k in cases:
            ds = kd.data_seed(s, kt, rep)
            did = f"{exp}-{s}-a-KT{kt}-r{rep}"
            for t in INITS:
                out.append({"fit_id": f"{did}-{arm}-k{k:02d}-t{t}", "exp": exp, "dataset_id": did, "n": 150,
                            "k_true": kt, "rep": rep, "k": k, "arm": arm, "series": s,
                            "fit_family_x": C2R_SERIES[s][arm.split("-")[0]],
                            "estimate_mu": arm.endswith("MU"), "family_y": kd.SERIES[s][1],
                            "num_iter": ITER["C2R"], "t": t, "data_seed": ds, **_seeds(ds, t),
                            "clap": kd.SERIES[s][1] != "gaussian"})
    else:
        raise ValueError(exp)
    assert len(out) == PLANNED[exp] <= CAPS.get(exp, CAPS["DIAG"]), (exp, len(out))
    assert len({j["fit_id"] for j in out}) == len(out)
    return out


def new_data_seeds() -> set[int]:
    s = {dataset_seed("B2", kt, r) for kt in (3, 7) for r in range(10)}
    s |= {dataset_seed("NS", kt, r, n) for n in NS_N for kt in (3, 7) for r in range(NS_REPS)}
    return s
