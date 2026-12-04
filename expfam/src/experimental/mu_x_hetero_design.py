"""MUX-HET: heterogeneous multi-attribute + mu_x pilot (trial; lineage E prototype, per-column X).

Generative model (one latent Z for all three attribute blocks and for Y):

    z_i ~ N(0, I_K)
    x_ic ~ Bernoulli(sigmoid(mu_c + f_c^T z_i))          c = 0..4    (X_B)
    x_ic ~ Poisson(exp(mu_c + f_c^T z_i))                c = 5..9    (X_P)
    x_ic ~ N(mu_c + f_c^T z_i, SIGMA_G^2)                 c = 10..14  (X_G)
    y_ij ~ Bernoulli(sigmoid(w0 + W_TRUE z_i^T z_j))      i < j, symmetric

    F: build_full_rank_loadings(d=15, k=K_TRUE, f_scale = K-exp2 regime a) for all 15 rows (same rule as MUX)
    mu: fixed grids per block (no randomness, same for every dataset):
        Bernoulli  linspace(-2.5, 1.0, 5)      baseline probability 0.08 .. 0.73
        Poisson    linspace(log 0.5, log 8, 5) baseline rate 0.5 .. 8
        Gaussian   linspace(-1.0, 3.0, 5)      SIGMA_G = 1.0
    w0: the K-exp2 / FAIR-X calibration for population edge probability 0.20.
    RNG order: Z, F, X_B, X_P, X_G noise, Y.

Fits (Y Bernoulli, K fitted = K_TRUE, 40 iterations, L = 10, 2 inits, consistent numerics, fail_fast):

    M1  per-column correct families, mu estimated              (proposed)
    M2  per-column correct families, mu fixed 0
    M3  all-Gaussian on raw X, mu estimated                     (intercept-aligned comparator)
    M4  Y only: em_runner fix_x=True (F = 0 fixed, X carries no signal; mu fixed 0)
    held-out Y (init 0): M1, M3

Not adopted: per-column families remain a prototype.  Nothing in this module fits a model.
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

DESIGN_VERSION = "mux-het-design-v1"
N, D = 150, 15
REGIME, W_TRUE, L_MC = "a", 1.0, 10
K_TRUES = (3, 7)
REPS = tuple(range(5))
INITS = (0, 1)
BUDGET = 40
SERIES = "HX"
FAMILIES = ["bernoulli"] * 5 + ["poisson"] * 5 + ["gaussian"] * 5
BLOCKS = {"bernoulli": slice(0, 5), "poisson": slice(5, 10), "gaussian": slice(10, 15)}
MU_GRID = {"bernoulli": (-2.5, 1.0), "poisson": (float(np.log(0.5)), float(np.log(8.0))), "gaussian": (-1.0, 3.0)}
SIGMA_G = 1.0
MODELS = {
    "M1": {"family_x_list": FAMILIES, "estimate_mu": True, "fix_x": False, "role": "proposed"},
    "M2": {"family_x_list": FAMILIES, "estimate_mu": False, "fix_x": False, "role": "no intercept"},
    "M3": {"family_x_list": None, "estimate_mu": True, "fix_x": False, "role": "all-Gaussian + mu"},
    "M4": {"family_x_list": FAMILIES, "estimate_mu": False, "fix_x": True, "role": "Y only (F = 0)"},
}
HELDOUT_MODELS = ("M1", "M3")
HELDOUT_INIT = 0
SEED_BASE = 20_261_209_000

EXPECTED_MAIN_FITS = len(K_TRUES) * len(REPS) * len(MODELS) * len(INITS)          # 80
EXPECTED_HELDOUT_FITS = len(K_TRUES) * len(REPS) * len(HELDOUT_MODELS)            # 20
assert (EXPECTED_MAIN_FITS, EXPECTED_HELDOUT_FITS) == (80, 20)


def true_mu() -> np.ndarray:
    mu = np.empty(D)
    for fam, sl in BLOCKS.items():
        mu[sl] = np.linspace(*MU_GRID[fam], 5)
    return mu


def data_seed(k_true: int, rep: int, base: int = SEED_BASE) -> int:
    return base + 10 * k_true + rep


def calibration(k_true: int) -> float:
    return float(fd.calibration(k_true)["w0"])


def generate(k_true: int, rep: int, w0: float, base: int = SEED_BASE) -> dict:
    seed = data_seed(k_true, rep, base)
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal((N, k_true))
    F = build_full_rank_loadings(rng, d=D, k=k_true, f_scale=kd.f_scale_of(REGIME, k_true))
    mu = true_mu()
    eta = mu[None, :] + Z @ F.T
    X = np.empty((N, D))
    b, p, g = BLOCKS["bernoulli"], BLOCKS["poisson"], BLOCKS["gaussian"]
    X[:, b] = rng.binomial(1, canonical_sigmoid(eta[:, b])).astype(np.float64)
    X[:, p] = rng.poisson(canonical_poisson_rate(eta[:, p], lambda_max=DEFAULT_POISSON_LAMBDA_MAX)).astype(float)
    X[:, g] = eta[:, g] + SIGMA_G * rng.standard_normal((N, 5))
    upper = np.triu(np.ones((N, N), dtype=bool), k=1)
    Y = np.zeros((N, N))
    Y[upper] = rng.binomial(1, canonical_sigmoid((w0 + W_TRUE * (Z @ Z.T))[upper])).astype(np.float64)
    Y = Y + Y.T
    return {"Z": Z, "F": F, "mu": mu, "X": X, "Y": Y, "seed": seed, "eta_x": eta}


def check_data(X: np.ndarray, Y: np.ndarray) -> list[str]:
    bad = []
    if X.shape != (N, D) or Y.shape != (N, N):
        bad.append("shape")
    if not np.all(np.isfinite(X)) or not np.all(np.isfinite(Y)):
        bad.append("non-finite")
    if not np.all(np.isin(X[:, BLOCKS["bernoulli"]], (0.0, 1.0))):
        bad.append("X_B not in {0,1}")
    xp = X[:, BLOCKS["poisson"]]
    if np.any(xp < 0) or np.any(xp != np.round(xp)):
        bad.append("X_P not a non-negative integer")
    if np.any(X.std(axis=0) == 0):
        bad.append("constant X column")
    if not np.all(np.isin(Y, (0.0, 1.0))) or not np.allclose(Y, Y.T):
        bad.append("Y not binary symmetric")
    return bad


def _job(kind, kt, rep, model, t):
    ds = data_seed(kt, rep)
    m = MODELS[model]
    return {"fit_id": f"{'MHH' if kind == 'heldout' else 'MHM'}-KT{kt}-r{rep}-{model}-t{t}", "kind": kind,
            "dataset_id": f"MH-KT{kt}-r{rep}", "series": SERIES, "k_true": kt, "rep": rep, "k": kt,
            "arm": model, "role": m["role"], "fit_family_x": "per-column" if m["family_x_list"] else "gaussian",
            "estimate_mu": m["estimate_mu"], "fix_x": m["fix_x"], "preprocess": "none", "t": t,
            "num_iter": BUDGET, "data_seed": ds, "init_seed": kd.init_seed(ds, t), "mc_seed": kd.mc_seed(ds, t),
            "mask_seed": fd.mask_seed(ds)}


def build_main_manifest() -> list[dict]:
    return [_job("main", kt, r, m, t) for kt in K_TRUES for r in REPS for m in MODELS for t in INITS]


def build_heldout_manifest() -> list[dict]:
    return [_job("heldout", kt, r, m, HELDOUT_INIT) for kt in K_TRUES for r in REPS for m in HELDOUT_MODELS]


def x_information_share(F: np.ndarray, eta: np.ndarray) -> dict:
    """DERIVED at the TRUE parameters: per block, trace of sum_i sum_c f_c f_c^T A''(eta_ic) / phi_c, i.e.
    the block's share of the expected X Fisher information about Z (conditional on Z).  A description of
    the generative model, not of any fit."""
    out = {}
    for fam, sl in BLOCKS.items():
        e = eta[:, sl]
        if fam == "bernoulli":
            s = canonical_sigmoid(e)
            curv = s * (1 - s)
        elif fam == "poisson":
            curv = np.exp(e)
        else:
            curv = np.full_like(e, 1.0 / SIGMA_G ** 2)
        out[fam] = float(np.sum(curv.mean(axis=0) * np.sum(F[sl] ** 2, axis=1)))
    tot = sum(out.values())
    return {f: v / tot for f, v in out.items()} | {f"{f}_raw": v for f, v in out.items()}
