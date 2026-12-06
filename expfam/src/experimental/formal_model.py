"""Formal model entry point (mu_x model, adopted 2026-12-07 by the researcher's instruction).

Model (reports/mu_x_formal_transition_20261206/01_formal_model_spec.md):
    z_i   ~ N(0, I_K)
    x_ic  ~ ExpFam_c( eta_ic = mu_c + f_c^T z_i ),   family_c in {gaussian, bernoulli, poisson}  (per column)
    y_ij  ~ ExpFam_Y( w0 + w z_i^T z_j ),            i < j, undirected, family_Y in {gaussian, bernoulli, poisson}

This module is a THIN, computation-free front end.  The estimator is the existing lineage-E intercept estimator
(``em_runner_intercept.run_em_intercept`` -> ``em_runner.run_em_experimental`` with the intercept classes of
``model_dual_expfam_intercept``), unchanged:
    E-step  per-node Newton to the mode (max 10) + Laplace proposal, L = 10 samples, scale_Z (no centring)
    M-step  [mu | F]: closed form if all X columns are Gaussian, else Adam (lr 0.01, <= 50 steps);
            Sigma_X diagonal from the residual; w0, w: Adam (lr 0.01, <= 50 steps); sigma_Y^2 MLE (Gaussian Y)
    numerics 'consistent', failure_policy 'fail_fast'
Known limitation (KNOWN_ISSUES KI-024): the fixed-budget Adam M-step is not an exact maximiser, so Q is not
guaranteed to increase monotonically.  The estimator is FROZEN for the formal experiments; any change of the
M-step is a new estimator and needs its own comparison.

The restricted model (mu fixed at 0) is the pre-2026-12 model; it stays available as ``estimate_mu=False``
and is bit-identical to the parent lineage-E estimator (test_formal_model.py).  Results obtained with the
restricted model are NOT results of the formal model.

Parameter counts (C_Q = -2 Q_strict + p ln n is a Q-based ICL-type criterion, NOT Schwarz BIC; C_Lap v2 is a
Laplace approximation, NOT an exact marginal likelihood):
    K-dependent : p_K = K d - K (K - 1) / 2        (loadings modulo rotation; the only part that can change argmin K)
    K-free      : mu d (formal) / 0 (restricted), Gaussian-X variances d_G, w0 and w (2), sigma_Y^2 (1, Gaussian Y)
"""
from __future__ import annotations

import sys
from pathlib import Path

_HERE = Path(__file__).parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

FORMAL_MODEL_VERSION = "formal-mu-x-v1"
FAMILIES = ("gaussian", "bernoulli", "poisson")
ESTIMATOR = {
    "runner": "em_runner_intercept.run_em_intercept",
    "L": 10,
    "numerics_mode": "consistent",
    "failure_policy": "fail_fast",
    "compute_strict_Q": True,
    "mstep_q_diagnostic": True,
    "mstep": "[mu|F]: closed form (all Gaussian X) else Adam lr 0.01 <= 50; w0, w: Adam lr 0.01 <= 50",
}


def _families(d: int, family_x: str | None, family_x_list) -> list[str]:
    fams = list(family_x_list) if family_x_list is not None else [family_x] * d
    bad = sorted({f for f in fams if f not in FAMILIES})
    if len(fams) != d or bad:
        raise ValueError(f"formal model supports X families {FAMILIES} per column; got {bad or len(fams)}")
    return fams


def fit_formal(X, Y, family_y: str, k: int, *, family_x_list=None, family_x: str | None = None,
               estimate_mu: bool = True, num_iter: int, init_seed: int, mc_seed: int, train_mask=None,
               fix_x: bool = False) -> dict:
    """Fit the formal model (estimate_mu=True) or the restricted mu = 0 model (estimate_mu=False).

    Exactly one of family_x_list (per-column families) / family_x (one family for every column) is given.
    The all-columns-one-family case is passed through unchanged (family_x_list=None) so that it reproduces the
    existing single-family estimator bit for bit.
    """
    if (family_x_list is None) == (family_x is None):
        raise ValueError("give exactly one of family_x_list / family_x")
    if family_y not in FAMILIES:
        raise ValueError(f"formal model supports Y families {FAMILIES}; got {family_y}")
    _families(X.shape[1], family_x, family_x_list)
    import em_runner_intercept as eri
    return eri.run_em_intercept(
        X, Y, family_x if family_x is not None else "gaussian", family_y, int(k), estimate_mu=bool(estimate_mu),
        family_x_list=None if family_x_list is None else list(family_x_list), fix_x=bool(fix_x),
        L=ESTIMATOR["L"], num_iter=int(num_iter), numerics_mode=ESTIMATOR["numerics_mode"],
        failure_policy=ESTIMATOR["failure_policy"], init_seed=int(init_seed), mc_seed=int(mc_seed),
        compute_strict_Q=ESTIMATOR["compute_strict_Q"], mstep_q_diagnostic=ESTIMATOR["mstep_q_diagnostic"],
        train_mask=train_mask)


def parameter_counts(k: int, families_x: list[str], family_y: str, estimate_mu: bool = True) -> dict:
    """Free-parameter bookkeeping of the formal (or restricted) model; only 'k_dependent' depends on K."""
    d = len(families_x)
    p_k = k * d - k * (k - 1) // 2
    out = {"k_dependent_loadings": p_k,
           "intercept_mu": d if estimate_mu else 0,
           "gaussian_x_variances": sum(f == "gaussian" for f in families_x),
           "y_w0_w": 2,
           "y_sigma2": 1 if family_y == "gaussian" else 0}
    out["k_free_total"] = sum(v for key, v in out.items() if key != "k_dependent_loadings")
    out["total"] = p_k + out["k_free_total"]
    return out
