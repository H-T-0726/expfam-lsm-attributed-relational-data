"""MUX: design of the small intercept experiment (trial; lineage E prototype).

Question
--------
Separate the effect of the attribute intercept mu_x from the effect of the X-family specification, on
synthetic data generated WITH a non-zero intercept:

    x_ic ~ ExpFam_c( mu_c + f_c^T z_i ),  z_i ~ N(0, I),  y_ij ~ Bernoulli(sigmoid(w0 + w z_i^T z_j))

Arms (same data, same init / MC seeds within a dataset and init; Y always Bernoulli; X never transformed
except in the reference arm R):

    A  correct X family,  mu fixed at 0
    B  correct X family,  mu estimated          <- proposed
    C  Gaussian X,        mu fixed at 0          (raw X)
    D  Gaussian X,        mu estimated           (raw X)   <- primary comparator of B
    R  Gaussian X on column-standardised X, mu fixed 0  (the FAIR-X GS comparator; reference only)

Primary contrast: D_RMSE = RMSE(D) - RMSE(B) per dataset (positive = correct family better, intercepts
aligned).  Everything here is exploratory: 5 datasets per cell.

Nothing in this module fits a model.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import fair_x_design as fd  # noqa: E402
import k_exp2_design as kd  # noqa: E402
from data_generator_canonical import (  # noqa: E402
    DEFAULT_POISSON_LAMBDA_MAX,
    build_full_rank_loadings,
    canonical_poisson_rate,
    canonical_sigmoid,
)

DESIGN_VERSION = "mux-design-v1"
N, D = fd.N, fd.D                                   # 150, 15
REGIME = fd.REGIME                                  # "a"
W_TRUE = fd.W_TRUE                                  # 1.0
L_MC = fd.L_MC                                      # 10
K_TRUES = (3, 7)
REPS = tuple(range(5))
INITS = (0, 1)
BUDGET = 40
SERIES = {"PB": ("poisson", "bernoulli"), "BB": ("bernoulli", "bernoulli")}

# true intercepts: a fixed, evenly spaced grid per column (no randomness; same for every dataset)
MU_GRID = {"poisson": (float(np.log(0.5)), float(np.log(8.0))),      # baseline rate 0.5 .. 8 at z = 0
           "bernoulli": (-2.5, 1.0)}                                   # baseline prob 0.076 .. 0.73 at z = 0

ARMS = {
    "A": {"fit_x": "correct", "estimate_mu": False, "preprocess": "none", "role": "no-intercept correct"},
    "B": {"fit_x": "correct", "estimate_mu": True, "preprocess": "none", "role": "proposed"},
    "C": {"fit_x": "gaussian", "estimate_mu": False, "preprocess": "none", "role": "no-intercept Gaussian"},
    "D": {"fit_x": "gaussian", "estimate_mu": True, "preprocess": "none", "role": "primary comparator"},
    "R": {"fit_x": "gaussian", "estimate_mu": False, "preprocess": "standardize", "role": "reference (FAIR-X GS)"},
}
HELDOUT_ARMS = ("B", "D")
HELDOUT_INIT = 0
TEST_FRACTION = fd.TEST_FRACTION                    # 0.20

SEED_BASE = 20_261_206_000                          # MUX main data (disjoint from K-exp2, FAIR-X, V3)
VERIFY_SEED_BASE = 20_261_207_000                   # V3 verification data only (never used by MUX main)

EXPECTED_MAIN_FITS = len(SERIES) * len(K_TRUES) * len(REPS) * len(ARMS) * len(INITS)       # 200
EXPECTED_HELDOUT_FITS = len(SERIES) * len(K_TRUES) * len(REPS) * len(HELDOUT_ARMS)        # 40
assert (EXPECTED_MAIN_FITS, EXPECTED_HELDOUT_FITS) == (200, 40)


class DesignStop(RuntimeError):
    """A frozen rule cannot be met; stop and let a human decide."""


def true_mu(family_x: str, d: int = D) -> np.ndarray:
    lo, hi = MU_GRID[family_x]
    return np.linspace(lo, hi, d)


def data_seed(series: str, k_true: int, rep: int, base: int = SEED_BASE) -> int:
    return base + 100 * list(SERIES).index(series) + 10 * k_true + rep


def init_seed(ds: int, t: int) -> int:
    return kd.init_seed(ds, t)


def mc_seed(ds: int, t: int) -> int:
    return kd.mc_seed(ds, t)


def calibration(k_true: int) -> float:
    """Bernoulli-Y w0 for a population edge probability of 0.20 (K-exp2 rule; unaffected by mu_x)."""
    return float(fd.calibration(k_true)["w0"])


def generate(series: str, k_true: int, rep: int, w0: float, base: int = SEED_BASE) -> dict:
    """(Z, F, mu, X, Y) drawn literally from the model with intercept.  RNG order: Z, F, X, Y."""
    fx, fy = SERIES[series]
    seed = data_seed(series, k_true, rep, base)
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal((N, k_true))
    F = build_full_rank_loadings(rng, d=D, k=k_true, f_scale=kd.f_scale_of(REGIME, k_true))
    mu = true_mu(fx)
    eta_x = mu[None, :] + Z @ F.T
    if fx == "bernoulli":
        X = rng.binomial(1, canonical_sigmoid(eta_x)).astype(np.float64)
    else:
        X = rng.poisson(canonical_poisson_rate(eta_x, lambda_max=DEFAULT_POISSON_LAMBDA_MAX)).astype(np.float64)
    upper = np.triu(np.ones((N, N), dtype=bool), k=1)
    eta_y = (w0 + W_TRUE * (Z @ Z.T))[upper]
    Y = np.zeros((N, N))
    Y[upper] = rng.binomial(1, canonical_sigmoid(eta_y)).astype(np.float64)
    Y = Y + Y.T
    return {"Z": Z, "F": F, "mu": mu, "X": X, "Y": Y, "seed": seed, "family_x": fx, "family_y": fy}


def check_data(series: str, X: np.ndarray, Y: np.ndarray) -> list[str]:
    return fd.check_data(series, X, Y)


def preprocess(X: np.ndarray, how: str) -> np.ndarray:
    return fd.preprocess(X, how)


def fit_family_x(series: str, arm: str) -> str:
    return SERIES[series][0] if ARMS[arm]["fit_x"] == "correct" else "gaussian"


def _job(kind, series, kt, rep, arm, t):
    ds = data_seed(series, kt, rep)
    a = ARMS[arm]
    return {"fit_id": f"{'MXH' if kind == 'heldout' else 'MXM'}-{series}-KT{kt}-r{rep}-{arm}-t{t}",
            "kind": kind, "dataset_id": f"MX-{series}-KT{kt}-r{rep}", "series": series,
            "k_true": kt, "rep": rep, "k": kt, "arm": arm, "role": a["role"],
            "fit_family_x": fit_family_x(series, arm), "fit_family_y": "bernoulli",
            "estimate_mu": a["estimate_mu"], "preprocess": a["preprocess"], "t": t,
            "num_iter": BUDGET, "data_seed": ds, "init_seed": init_seed(ds, t), "mc_seed": mc_seed(ds, t),
            "mask_seed": fd.mask_seed(ds)}


def build_main_manifest() -> list[dict]:
    return [_job("main", s, kt, r, a, t) for s in SERIES for kt in K_TRUES for r in REPS
            for a in ARMS for t in INITS]


def build_heldout_manifest() -> list[dict]:
    return [_job("heldout", s, kt, r, a, HELDOUT_INIT) for s in SERIES for kt in K_TRUES for r in REPS
            for a in HELDOUT_ARMS]


def mu_rmse(mu_hat: np.ndarray, mu_true: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(mu_hat) - np.asarray(mu_true)) ** 2)))
