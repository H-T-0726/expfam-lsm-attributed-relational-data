"""FAIR-X: frozen design rules for the fair Gaussian-X comparison (pure functions).

Research question (researcher, 2026-12-04)
------------------------------------------
Does modelling the attribute family of X correctly recover the shared latent
structure Z more accurately than a conventional Gaussian-X model whose
preprocessing follows the original-paper practice, and does the effect depend
on the data family?

Data (same generator rules as K-exp2 regime a; literal canonical draws)
  PB  Poisson X / Bernoulli Y   = K-exp2 series A, regime a, SAME data seeds
  BB  Bernoulli X / Bernoulli Y = new series, own seed block (no overlap)
  n = 150, d = 15, K_TRUE in {3, 7}, 10 datasets per cell, 2 initial values.

Arms (Y model is always the correct Bernoulli; only the X model / X input differ)
  COR  correct X family (Poisson for PB, Bernoulli for BB), X raw   [proposed]
  GS   Gaussian X on column-standardised X (mean 0, sd 1)          [PRIMARY comparator]
  GC   Gaussian X on column-centred X                              [reference]
  GR   Gaussian X on raw X (no intercept, no centring)             [reference; = Exp4/W1 style]

Why GS is the primary comparator
  * The original model has a mean term mu_x.  The reproduction implementation
    (reproduction/src/model.py, "mu_x is omitted (assumed 0)") instead z-scores X
    (reproduction/src/data_generator.py, normalize_zscore).  GS follows that practice.
  * No estimator in this repository estimates mu_x jointly.  Centring fixes the
    intercept at the column sample mean; the joint MLE would be
    mu_l = xbar_l - f_l' zbar, so the two coincide only when the latent sample
    mean zbar is 0 (not enforced: scale_Z rescales but does not centre).  GS / GC
    are therefore "close to" the original model, not identical to it.
  * With a free diagonal Sigma_X, the Gaussian-X objective is equivariant under
    column rescaling (f_l -> s_l f_l, sigma_l^2 -> s_l^2 sigma_l^2, constant
    Jacobian), so GS and GC have the same maximiser in Z.  The MCEM PATH differs:
    the first E-step uses Sigma = I and a random F that do not rescale with X.
    GC is kept to show how much of a GS-vs-COR difference that path accounts for.

Iterations: every fit is run twice, with num_iter = 10 (the K-exp2 / MISSPEC-K
budget) and num_iter = 40, by the unchanged production runner em_runner.  40 is
a larger fixed budget, NOT convergence.  The two budgets share data, init and MC
seeds; with no NaN the first 10 iterations are the same computation.

Secondary (held-out Y): COR and GS only, init t = 0, num_iter = 40, trained on
the upper-triangle pairs NOT in a frozen 20 % test mask; scored on the test pairs.
Held-out X prediction is NOT evaluated (the estimators have no X mask).

Lineage E (DualExpFamLSMConsistent, consistent numerics, fail_fast): prototype.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import k_exp2_design as kd  # noqa: E402

DESIGN_VERSION = "fair-x-design-v1"
REGIME = "a"
N, D = kd.N, kd.D                       # 150, 15
K_TRUES = (3, 7)
REPS = tuple(range(10))
INITS = (0, 1)
L_MC = kd.L_MC                          # 10
BUDGETS = (10, 40)
PRIMARY_BUDGET = 40
SERIES = {"PB": ("poisson", "bernoulli"), "BB": ("bernoulli", "bernoulli")}
KEXP2_SERIES_OF = {"PB": "A"}           # PB reuses K-exp2 series A datasets
BB_SEED_BASE = 20_261_204_000           # disjoint from K-exp2 (20_261_125_000 + 100_000 * idx, idx <= 3)
W_TRUE = 1.0                            # K-exp2 regime a, series A/O/C
ARMS = {
    "COR": {"role": "proposed", "fit_x": "correct", "preprocess": "none"},
    "GS": {"role": "primary_comparator", "fit_x": "gaussian", "preprocess": "standardize"},
    "GC": {"role": "reference", "fit_x": "gaussian", "preprocess": "center"},
    "GR": {"role": "reference", "fit_x": "gaussian", "preprocess": "none"},
}
HELDOUT_ARMS = ("COR", "GS")
HELDOUT_INIT = 0
HELDOUT_BUDGET = 40
TEST_FRACTION = 0.20
FIT_FAMILY_Y = "bernoulli"

EXPECTED_MAIN_FITS = len(SERIES) * len(K_TRUES) * len(REPS) * len(ARMS) * len(INITS) * len(BUDGETS)   # 640
EXPECTED_HELDOUT_FITS = len(SERIES) * len(K_TRUES) * len(REPS) * len(HELDOUT_ARMS)                    # 80
EXPECTED_DATASETS = len(SERIES) * len(K_TRUES) * len(REPS)                                            # 40
assert (EXPECTED_MAIN_FITS, EXPECTED_HELDOUT_FITS, EXPECTED_DATASETS) == (640, 80, 40)


class DesignStop(RuntimeError):
    """A frozen rule cannot be met; the run stops and a human decides."""


# ----------------------------------------------------------------------------- seeds / ids

def data_seed(series: str, k_true: int, rep: int) -> int:
    if series == "PB":
        return kd.data_seed("A", k_true, rep)
    if series == "BB":
        return BB_SEED_BASE + 1_000 * k_true + rep
    raise ValueError(series)


def init_seed(ds: int, t: int) -> int:
    return kd.init_seed(ds, t)


def mc_seed(ds: int, t: int) -> int:
    return kd.mc_seed(ds, t)


def mask_seed(ds: int) -> int:
    return ds * 10 + 9                   # not used by init (ds*10+t) or MC (ds*10+5+t)


def dataset_id(series: str, k_true: int, rep: int) -> str:
    return f"FX-{series}-KT{k_true}-r{rep}"


def fit_family_x(series: str, arm: str) -> str:
    return SERIES[series][0] if ARMS[arm]["fit_x"] == "correct" else "gaussian"


def _job(kind, series, kt, rep, arm, t, budget):
    ds = data_seed(series, kt, rep)
    tag = "M" if kind == "main" else "H"
    return dict(
        fit_id=f"FX{tag}-{series}-KT{kt}-r{rep}-{arm}-t{t}-it{budget:02d}", kind=kind,
        dataset_id=dataset_id(series, kt, rep), series=series, k_true=kt, rep=rep, k=kt,
        arm=arm, role=ARMS[arm]["role"], preprocess=ARMS[arm]["preprocess"],
        true_family_x=SERIES[series][0], true_family_y=SERIES[series][1],
        fit_family_x=fit_family_x(series, arm), fit_family_y=FIT_FAMILY_Y,
        t=t, num_iter=budget, data_seed=ds, init_seed=init_seed(ds, t), mc_seed=mc_seed(ds, t),
        mask_seed=mask_seed(ds) if kind == "heldout" else "")


def build_main_manifest() -> list[dict]:
    return [_job("main", s, kt, r, a, t, b)
            for s in SERIES for kt in K_TRUES for r in REPS
            for a in ARMS for t in INITS for b in BUDGETS]


def build_heldout_manifest() -> list[dict]:
    return [_job("heldout", s, kt, r, a, HELDOUT_INIT, HELDOUT_BUDGET)
            for s in SERIES for kt in K_TRUES for r in REPS for a in HELDOUT_ARMS]


def manifest_sha256(rows: list[dict]) -> str:
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()


# ----------------------------------------------------------------------------- data

def calibration(k_true: int) -> dict:
    """Bernoulli-Y w0 (population mean edge probability 0.20), K-exp2 rule and checks."""
    return kd.calibrate_bernoulli_w0(W_TRUE, k_true)


def generate(series: str, k_true: int, rep: int, w0: float):
    fx, fy = SERIES[series]
    return kd.generate_canonical_data(
        n=N, d=D, k=k_true, seed=data_seed(series, k_true, rep), family_x=fx, family_y=fy,
        f_scale=kd.f_scale_of(REGIME, k_true), sigma_x_var=kd.SIGMA_X_VAR, w0=w0, w=W_TRUE,
        sigma_y_sd=kd.SIGMA_Y_SD)


def check_data(series: str, X: np.ndarray, Y: np.ndarray) -> list[str]:
    """Support / degeneracy problems (empty = usable).  Any problem -> DesignStop."""
    bad = []
    fx = SERIES[series][0]
    if X.shape != (N, D) or Y.shape != (N, N):
        bad.append("shape")
    if not np.all(np.isfinite(X)) or not np.all(np.isfinite(Y)):
        bad.append("non-finite")
    if fx == "bernoulli" and not np.all(np.isin(X, (0.0, 1.0))):
        bad.append("X not in {0,1}")
    if fx == "poisson" and (np.any(X < 0) or np.any(X != np.round(X))):
        bad.append("X not a non-negative integer")
    if not np.all(np.isin(Y, (0.0, 1.0))):
        bad.append("Y not in {0,1}")
    if not np.allclose(Y, Y.T):
        bad.append("Y not symmetric")
    if np.any(X.std(axis=0) == 0):
        bad.append("constant X column (standardisation undefined)")
    return bad


def preprocess(X: np.ndarray, how: str) -> np.ndarray:
    """Column transformation over all n nodes (population sd, ddof = 0)."""
    if how == "none":
        return X
    mu = X.mean(axis=0, keepdims=True)
    if how == "center":
        return X - mu
    if how == "standardize":
        sd = X.std(axis=0, keepdims=True)
        if np.any(sd == 0):
            raise DesignStop("constant X column")
        return (X - mu) / sd
    raise ValueError(how)


def test_mask(ds: int, n: int = N) -> np.ndarray:
    """Symmetric boolean matrix, True on the held-out (test) pairs, False on the diagonal.
    Exactly round(TEST_FRACTION * n(n-1)/2) upper-triangle pairs, drawn without replacement."""
    iu = np.triu_indices(n, 1)
    m = len(iu[0])
    n_test = int(round(TEST_FRACTION * m))
    pick = np.random.default_rng(mask_seed(ds)).choice(m, size=n_test, replace=False)
    out = np.zeros((n, n), dtype=bool)
    out[iu[0][pick], iu[1][pick]] = True
    return out | out.T


def train_mask_from_test(test: np.ndarray) -> np.ndarray:
    tr = ~test
    np.fill_diagonal(tr, False)
    return tr


# ----------------------------------------------------------------------------- metrics

def procrustes_rmse(Z_hat: np.ndarray, Z_true: np.ndarray, center: bool) -> float:
    """RMSE after the optimal orthogonal rotation (no scaling).  center=True first
    subtracts each column mean from BOTH matrices (PRIMARY); center=False is the
    MISSPEC-K / K-exp2 definition (secondary)."""
    A = np.asarray(Z_hat, float)
    B = np.asarray(Z_true, float)
    if A.shape != B.shape:
        raise ValueError(f"shape {A.shape} != {B.shape}")
    if center:
        A = A - A.mean(axis=0, keepdims=True)
        B = B - B.mean(axis=0, keepdims=True)
    U, _, Vt = np.linalg.svd(A.T @ B)
    return float(np.sqrt(np.mean((A @ (U @ Vt) - B) ** 2)))


def heldout_bernoulli_logscore(Y: np.ndarray, test: np.ndarray, Z_samples: np.ndarray,
                               w0: float, w: float) -> float:
    """Mean over test pairs (i<j) of log( (1/L) sum_l Bernoulli(y_ij | sigmoid(w0 + w z_i^l.z_j^l)) ).
    Z_samples: (n, k, L) from the final E-step of a fit trained WITHOUT the test pairs."""
    iu = np.where(np.triu(test, 1))
    ll = []
    for l in range(Z_samples.shape[2]):
        Zl = Z_samples[:, :, l]
        eta = w0 + w * np.sum(Zl[iu[0]] * Zl[iu[1]], axis=1)
        y = Y[iu]
        ll.append(y * -np.logaddexp(0.0, -eta) + (1 - y) * -np.logaddexp(0.0, eta))
    ll = np.stack(ll)                                   # (L, pairs)
    mx = ll.max(axis=0)
    return float(np.mean(mx + np.log(np.mean(np.exp(ll - mx), axis=0))))


def constant_logscore(Y: np.ndarray, test: np.ndarray) -> float:
    """Reference: test score of the train-pair edge density (no Z)."""
    tr = np.triu(train_mask_from_test(test), 1)
    p = float(np.clip(Y[tr].mean(), 1e-12, 1 - 1e-12))
    y = Y[np.triu(test, 1)]
    return float(np.mean(y * math.log(p) + (1 - y) * math.log(1 - p)))


def array_hash(a: np.ndarray) -> str:
    return kd.array_hash(a)
